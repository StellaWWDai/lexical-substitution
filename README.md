# Lexical Substitution with WordNet, Word2Vec, and BERT

A Python implementation of the **lexical substitution** task — finding contextually appropriate word replacements in sentences. For example, given:

> *"Anyway, my pants are getting **tighter** every day."*

the system proposes substitutes like *constricting*, *small*, or *uncomfortable*. But for:

> *"If your money is **tight**, don't cut corners."*

it correctly shifts to *scarce*, *limited*, or *sparse* — demonstrating context-sensitivity.

This project implements five progressively sophisticated approaches, from WordNet frequency baselines to transformer-based models.

## Approaches & Results

| # | Method | Precision | Recall | Mode P | Mode R |
|---|--------|-----------|--------|--------|--------|
| 1 | WordNet Frequency Baseline | 0.098 | 0.098 | 0.136 | 0.136 |
| 2 | Simple Lesk (WSD) | 0.094 | 0.094 | 0.136 | 0.136 |
| 3 | Word2Vec Nearest Synonym | 0.115 | 0.115 | 0.170 | 0.170 |
| 4 | DistilBERT Masked LM | 0.117 | 0.117 | 0.175 | 0.175 |
| 5 | Context-Aware Word2Vec (best) | **0.119** | **0.119** | **0.175** | **0.175** |

*Evaluated on the SemEval 2007 Task 10 trial data (298 instances, 5 annotators).*

### Method Details

**1. WordNet Frequency Baseline** — Retrieves all synsets for the target word and returns the synonym with the highest total corpus frequency across all senses.

**2. Simple Lesk Algorithm** — Performs word sense disambiguation by computing overlap between synset definitions (augmented with examples and hypernym definitions) and the sentence context. Returns the most frequent synonym from the best-matching synset.

**3. Word2Vec Nearest Synonym** — Uses pre-trained Google News Word2Vec embeddings (300d) to rank WordNet candidates by cosine similarity to the target word.

**4. DistilBERT Masked LM** — Replaces the target word with `[MASK]` and uses DistilBERT to score candidate synonyms in context, combining WordNet's synonym generation with BERT's contextual understanding.

**5. Context-Aware Word2Vec** — Combines two Word2Vec signals: similarity to the target word *and* average similarity to all context words in the sentence. This allows the model to prefer substitutes that fit the surrounding context.

## Project Structure

```
├── lexsub_main.py       # Core implementation of all 5 methods
├── lexsub_xml.py        # XML parser for SemEval trial data
├── lexsub_trial.xml     # Input trial data (300 sentences)
├── gold.trial            # Gold-standard annotations (5 judges)
├── score.pl              # Official SemEval 2007 scoring script
├── requirements.txt      # Python dependencies
└── README.md
```

## Setup

### Prerequisites

- Python 3.8+
- [Perl](https://www.perl.org/) (for the scoring script)

### Installation

```bash
git clone https://github.com/<your-username>/lexical-substitution.git
cd lexical-substitution

pip install -r requirements.txt

# Download NLTK data
python -c "import nltk; nltk.download('wordnet'); nltk.download('stopwords')"
```

### Download Pre-trained Word2Vec Embeddings

Download the [Google News Word2Vec vectors](https://drive.google.com/uc?id=0B7XkCwpI5KDYNlNUTTlSS21pQmM&export=download) (~1.5 GB) and place the file in the project root:

```
GoogleNews-vectors-negative300.bin.gz
```

> **Note:** The DistilBERT model will be downloaded automatically on first run via Hugging Face.

## Usage

### Run the best predictor

```bash
python lexsub_main.py lexsub_trial.xml > predictions.predict
```

### Evaluate predictions

```bash
perl score.pl predictions.predict gold.trial
```

### Run a specific method

Edit the `__main__` block in `lexsub_main.py` to select a predictor:

```python
# WordNet Frequency Baseline
prediction = wn_frequency_predictor(context)

# Simple Lesk Algorithm
prediction = wn_simple_lesk_predictor(context)

# Word2Vec Nearest Synonym
prediction = predictor.predict_nearest(context)

# DistilBERT Masked LM
prediction = bert_predictor.predict(context)

# Context-Aware Word2Vec (default / best)
prediction = predictor.predict_context_aware(context)
```

## Key Takeaways

- **WordNet alone** provides strong synonym candidates but cannot distinguish word senses in context.
- **The Lesk algorithm** attempts WSD but struggles with sparse overlap between definitions and context.
- **Word2Vec** improves over frequency baselines by leveraging distributional semantics.
- **BERT's masked LM** excels at contextual prediction but is limited by the small candidate set from WordNet.
- **Combining context similarity with target similarity** (Method 5) yields the best results by accounting for both the target meaning and surrounding context.

## References

- McCarthy, D. & Navigli, R. (2007). [SemEval-2007 Task 10: English Lexical Substitution Task](https://aclanthology.org/S07-1009/). *SemEval 2007*.
- Mikolov, T. et al. (2013). [Distributed Representations of Words and Phrases and their Compositionality](https://arxiv.org/abs/1310.4546). *NeurIPS 2013*.
- Sanh, V. et al. (2019). [DistilBERT, a distilled version of BERT](https://arxiv.org/abs/1910.01108). *NeurIPS 2019 Workshop*.

## License

MIT
