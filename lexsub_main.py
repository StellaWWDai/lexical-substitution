#!/usr/bin/env python
"""
Lexical Substitution using WordNet, Word2Vec, and BERT.

This module implements multiple approaches to the lexical substitution task,
where the goal is to find contextually appropriate replacements for target
words in sentences. Methods range from WordNet-based baselines to
neural approaches using pre-trained Word2Vec and DistilBERT models.

Based on the SemEval 2007 Task 10 shared task.
"""

import sys
import string
from typing import List, Set

import numpy as np
import gensim
import transformers

from nltk.corpus import wordnet as wn
from nltk.corpus import stopwords

from lexsub_xml import read_lexsub_xml
from lexsub_xml import Context


def tokenize(s: str) -> List[str]:
    """
    A naive tokenizer that splits on punctuation and whitespace.

    Args:
        s: Input string to tokenize.

    Returns:
        List of lowercase tokens with punctuation removed.
    """
    s = "".join(" " if x in string.punctuation else x for x in s.lower())
    return s.split()


def get_candidates(lemma: str, pos: str) -> Set[str]:
    """
    Retrieve candidate synonyms from WordNet for a given lemma and POS tag.

    Looks up all synsets containing the lemma, then collects all lemmas from
    those synsets as potential substitutes.

    Args:
        lemma: The base form of the target word.
        pos: Part-of-speech tag ('a', 'n', 'v', or 'r').

    Returns:
        A set of candidate synonym strings (excluding the input lemma).
    """
    candidates = []
    for lex in wn.lemmas(lemma, pos):
        for syn_lex in lex.synset().lemmas():
            if syn_lex.name() != lemma:
                candidates.append(syn_lex.name().replace('_', ' '))
    return set(candidates)


def wn_frequency_predictor(context: Context) -> str:
    """
    Predict a substitute using WordNet frequency counts.

    For each synset containing the target word, collect all co-occurring lemmas
    and sum their corpus frequency counts. Return the lemma with the highest
    total frequency.

    Args:
        context: A Context object containing the target word and its sentence.

    Returns:
        The highest-frequency synonym as a string.
    """
    freq = {}
    for lex in wn.lemmas(context.lemma, context.pos):
        for syn_lex in lex.synset().lemmas():
            if syn_lex.name() != context.lemma:
                name = syn_lex.name().replace('_', ' ')
                freq[name] = freq.get(name, 0) + syn_lex.count()
    return max(freq, key=freq.get)


def wn_simple_lesk_predictor(context: Context) -> str:
    """
    Predict a substitute using the Simple Lesk algorithm for word sense disambiguation.

    Computes overlap between synset definitions (augmented with examples and
    hypernym definitions) and the sentence context. Selects the synset with
    the highest overlap, then returns the most frequent lemma from that synset.

    Falls back to the most frequent synset if no overlap is found.

    Args:
        context: A Context object containing the target word and its sentence.

    Returns:
        The best substitute word as a string.
    """
    stop_words = set(stopwords.words('english'))
    sentence = set(context.left_context + context.right_context) - stop_words

    overlap_scores = {}
    lexemes = wn.lemmas(context.lemma, context.pos)

    for lemma in lexemes:
        syn = lemma.synset()

        # Build extended definition: definition + examples + hypernym info
        definition = tokenize(syn.definition())
        for example in syn.examples():
            definition += tokenize(example)
        for hyper in syn.hypernyms():
            definition += tokenize(hyper.definition())
            for hyper_ex in hyper.examples():
                definition += tokenize(hyper_ex)

        definition_set = set(definition) - stop_words
        overlap_scores[lemma] = len(definition_set & sentence)

    # Rank synsets by overlap, then select the most frequent lemma from the best one
    ranked_overlap = dict(sorted(overlap_scores.items(), key=lambda x: x[1], reverse=True))
    freq = {}

    for key in list(ranked_overlap.keys()):
        for lemma in lexemes:
            syn = lemma.synset()
            if lemma == key:
                for lem in syn.lemmas():
                    freq[lem.name()] = lem.count()
        if context.lemma in freq:
            del freq[context.lemma]
        if len(freq) >= 1:
            break

    ranked_names = dict(sorted(freq.items(), key=lambda x: x[1], reverse=True))
    return list(ranked_names.keys())[0].replace('_', ' ')


class Word2VecSubst:
    """
    Lexical substitution using pre-trained Word2Vec embeddings.

    Uses cosine similarity between word vectors to rank candidate synonyms
    obtained from WordNet.

    Attributes:
        model: A gensim KeyedVectors model loaded from a pre-trained binary file.
    """

    def __init__(self, filename: str):
        """
        Load a pre-trained Word2Vec model.

        Args:
            filename: Path to the pre-trained word vectors file (binary format).
        """
        self.model = gensim.models.KeyedVectors.load_word2vec_format(filename, binary=True)

    def predict_nearest(self, context: Context) -> str:
        """
        Predict a substitute by finding the WordNet candidate most similar
        to the target word in Word2Vec embedding space.

        Args:
            context: A Context object containing the target word and its sentence.

        Returns:
            The candidate synonym with the highest cosine similarity to the target.
        """
        candidates = get_candidates(context.lemma, context.pos)
        best_word = ''
        best_score = 0

        for candidate in candidates:
            try:
                sim = self.model.similarity(candidate, context.lemma)
                if sim >= best_score:
                    best_score = sim
                    best_word = candidate
            except KeyError:
                pass

        return best_word

    def predict_context_aware(self, context: Context) -> str:
        """
        Context-aware prediction using Word2Vec.

        Combines two signals: (1) similarity between each candidate and the
        target word, and (2) average similarity between each candidate and all
        context words. This allows the model to prefer substitutes that fit
        the surrounding sentence.

        Args:
            context: A Context object containing the target word and its sentence.

        Returns:
            The best context-aware substitute word.
        """
        candidates = get_candidates(context.lemma, context.pos)
        context_words = context.left_context + context.right_context
        scores = {}

        for candidate in candidates:
            scores[candidate] = 0
            # Average similarity to context words
            for word in context_words:
                try:
                    scores[candidate] += self.model.similarity(candidate, word) / len(context_words)
                except KeyError:
                    pass
            # Add similarity to target lemma
            try:
                scores[candidate] += self.model.similarity(candidate, context.lemma)
            except KeyError:
                pass

        return max(scores, key=scores.get)


class BertPredictor:
    """
    Lexical substitution using DistilBERT's masked language model.

    Replaces the target word with [MASK] and uses DistilBERT to score
    candidate synonyms in context. Combines WordNet's synonym candidates
    with BERT's contextual understanding.

    Attributes:
        tokenizer: DistilBERT tokenizer for input encoding.
        model: Pre-trained DistilBERT masked language model.
    """

    def __init__(self):
        """Load the pre-trained DistilBERT model and tokenizer."""
        self.tokenizer = transformers.DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
        self.model = transformers.TFDistilBertForMaskedLM.from_pretrained('distilbert-base-uncased')

    def predict(self, context: Context) -> str:
        """
        Predict a substitute using BERT's masked language model.

        Constructs a masked sentence from the context, runs it through
        DistilBERT, and selects the highest-scoring WordNet candidate
        at the masked position.

        Args:
            context: A Context object containing the target word and its sentence.

        Returns:
            The WordNet candidate that BERT scores highest in context.
        """
        candidates = get_candidates(context.lemma, context.pos)

        # Reconstruct the sentence with [MASK] replacing the target word
        full = context.left_context[0]
        for i in range(len(context.left_context) - 1):
            if context.left_context[i + 1].isalpha():
                full = full + ' ' + context.left_context[i + 1]
            else:
                full += context.left_context[i + 1]
        full = full + ' ' + '[MASK]'
        for i in context.right_context:
            if i.isalpha():
                full = full + ' ' + i
            else:
                full = full + i

        # Encode and locate the [MASK] token
        input_toks = self.tokenizer.encode(full)
        tokenized_input = self.tokenizer.convert_ids_to_tokens(input_toks)
        mask_index = tokenized_input.index('[MASK]')

        # Get model predictions
        input_mat = np.array(input_toks).reshape((1, -1))
        outputs = self.model.predict(input_mat, verbose=0)
        predictions = outputs[0]

        # Rank vocabulary by score at the masked position
        best_words = np.argsort(predictions[0][mask_index])[::-1]
        words = self.tokenizer.convert_ids_to_tokens(best_words)

        # Return the highest-scoring WordNet candidate
        for word in words:
            word = word.replace('_', ' ')
            if word in candidates:
                return word

        return ''


if __name__ == "__main__":

    W2VMODEL_FILENAME = 'GoogleNews-vectors-negative300.bin.gz'
    predictor = Word2VecSubst(W2VMODEL_FILENAME)
    bert_predictor = BertPredictor()

    for context in read_lexsub_xml(sys.argv[1]):
        # Best predictor: context-aware Word2Vec (Part 6)
        prediction = predictor.predict_context_aware(context)
        print("{}.{} {} :: {}".format(context.lemma, context.pos, context.cid, prediction))
