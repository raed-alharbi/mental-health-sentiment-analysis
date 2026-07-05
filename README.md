# Mental Health Sentiment Analysis (NLP)

**Course:** AI352 – Natural Language Processing | **Project:** Emotion / Mental Health Sentiment Classification

**Team:**
- Raed Abdulsalam Al-Maghdawi — 4403569
- Youssef Hleil Al-Juhani — 4402962
- Ahmed Adel Al-Awfi — 4403575

## Overview

This project applies Natural Language Processing to classify text into **7 mental-health-related categories** (Normal, Depression, Suicidal, Bipolar, Personality Disorder, Stress, Anxiety), comparing **traditional ML approaches** against a **fine-tuned Transformer (BERT / MentalBERT)** model.

The goal is to demonstrate how NLP can support early detection of emotional distress from text — with applications in mental health platforms, chatbots (e.g. Woebot-style), and clinical triage support.

## Dataset

- **Source:** [Kaggle — Mental Health Prediction](https://www.kaggle.com/datasets/footsurebead/mental-status?resource=download)
- **Size:** ~51,000 statements
- **Features:** `statement` (text) + `status` (label)
- **Classes (7):** Normal, Depression, Suicidal, Bipolar, Personality Disorder, Stress, Anxiety

| Class | Count |
|---|---|
| Normal | 16,343 |
| Depression | 15,404 |
| Suicidal | 10,651 |
| Bipolar | 7,041 |
| Personality Disorder | 7,002 |
| Stress | 6,989 |
| Anxiety | 3,841 |

> Note: the raw CSV is not included in this repo. Download it from Kaggle and place it locally before running the notebook.

## Methodology

**Shared preprocessing**
- Drop index column
- Label-encode the `status` column
- Stratified 70/30 train/test split (`random_state=42`)

**1. Traditional ML approach**
- Text cleaning: lowercasing, removing punctuation/special characters, whitespace normalization
- TF-IDF vectorization (1–3 n-grams, max 10,000 features)
- Models: **Logistic Regression** (`class_weight='balanced'`) and **LinearSVC**

**2. LLM / Deep Learning approach**
- Tokenization with `AutoTokenizer` (`bert-base-uncased`)
- Fine-tuning `AutoModelForSequenceClassification` (MentalBERT) via Hugging Face `Trainer`
- 3 epochs, learning rate 2e-5, weight decay 0.01, warmup ratio 0.06, early stopping on F1

**Evaluation:** Accuracy, Precision, Recall, F1-score (weighted + per-class)

## Results Summary

| Model | Accuracy | Weighted F1 |
|---|---|---|
| Logistic Regression | 82.3% | 82.0% |
| LinearSVC | 83.1% | 82.9% |
| **MentalBERT (fine-tuned)** | **88.1%** | **88.1%** |

MentalBERT outperformed both traditional models across every class, with the largest gains on the harder-to-distinguish **Depression** and **Suicidal** categories — the classes where accurate detection matters most.

## Repository Structure

```
.
├── mental_health_sentiment_analysis.ipynb   # Full notebook: preprocessing, ML + BERT training, evaluation
├── report/                                  # Project report (PDF)
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
jupyter notebook mental_health_sentiment_analysis.ipynb
```

## Ethical Note

This dataset and model deal with sensitive mental health content. Any real-world deployment must:
- Remove personal identifiers before processing
- Encrypt data in transit and at rest
- Never replace professional care — outputs should route users at risk to human support (e.g. crisis lines, clinicians), not attempt diagnosis

## References

- AI352: Natural Language Processing (Course Slides)
- [GeeksforGeeks: Understanding Logistic Regression](https://www.geeksforgeeks.org/machine-learning/understanding-logistic-regression/)
- [Hugging Face: BERT documentation](https://huggingface.co/docs/transformers/model_doc/bert)
- [Woebot Health](https://woebothealth.com)
- [NCBI Article — PMC8423345](https://pmc.ncbi.nlm.nih.gov/articles/PMC8423345/)
- [Kaggle: Mental Health Prediction Dataset](https://www.kaggle.com/datasets/footsurebead/mental-status?resource=download)
