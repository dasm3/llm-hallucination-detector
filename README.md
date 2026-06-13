# LLM Hallucination Detector

NLP binary classifier trained on multi-model, multi-domain benchmark data to detect factual hallucinations in LLM responses. Compares TF-IDF baselines against Sentence-BERT embeddings. Achieves AUC of X.XX. Built with scikit-learn, HuggingFace Transformers, and Python.

## Features

- Binary classification of factual hallucination vs factual response
- Multi-model, multi-domain benchmark dataset
- TF-IDF baseline comparison
- Sentence-BERT embedding pipeline
- Built with `scikit-learn`, `transformers`, and Python

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python evaluate.py
```

## Dependencies

- Python
- scikit-learn
- transformers
- sentence-transformers
- pandas
- numpy
- joblib
- tqdm
- torch
- datasets
- sklearn

## Notes

- Replace `X.XX` with the actual AUC score after evaluation.
- Designed for research and benchmarking of hallucination detection methods.
- Supports training and inference on LLM-generated responses.