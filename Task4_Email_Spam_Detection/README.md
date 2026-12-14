# OIBSIP Task 4 — Email Spam Detection
**Sania Anjum** | NLP and machine learning

This project uses the historical UCI SMS Spam Collection as a proxy for email spam detection. Source: https://archive.ics.uci.edu/dataset/228/sms+spam+collection (see supplied source readme for attribution).

## Method
5,574 raw messages; 5,129 after normalized duplicate and conflicting-label removal. Stratified 80/20 split (4,103 training, 1,026 test). Lowercase tokenization, punctuation separation, stopword removal with negations retained, and TF-IDF inside a pipeline. Five-fold stratified grid search compares dummy, Multinomial Naive Bayes, Logistic Regression and Linear SVM using training F1. Selected Multinomial NB (alpha 0.1, unigram/bigram, min_df 1).

## Held-out results
| Metric | Value |
|---|---:|
| Accuracy | 98.25% |
| Spam precision | 97.37% |
| Spam recall | 88.10% |
| Spam F1 | 92.50% |
| Training CV F1 | 93.24% |

897 correct ham, 111 correct spam, 3 false positives and 15 false negatives. Recall matters because missed spam can expose users to scams; precision matters because legitimate messages should not be blocked.

![Confusion matrix](images/confusion_matrix.png)
![Model comparison](images/model_comparison.png)
![Precision recall](images/precision_recall.png)

## Run locally
Use Python 3.13 (tested environment), install `pip install -r requirements.txt`, then launch `jupyter notebook` from this folder and run `SaniaAnjum_Task4.ipynb`. If the raw dataset is absent, download it from UCI and extract `SMSSpamCollection` into `data/`. Run `python predict.py "Claim your free prize now"` to use the saved model. Load only trusted joblib files and use matching dependency versions.

## Limitations
Historical SMS is not a representative modern email corpus. Near duplicates can remain. The held-out set is not external validation. Feature weights are associations, and false positives and false negatives remain. Do not automatically delete messages. Raw dataset is excluded from Git by default pending redistribution review.
