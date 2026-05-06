# Sentiment-Classifier
Feature-based sentiment classifier for movie reviews with unigram, bigram, and enhanced TF-IDF-style features, implemented with perceptron and logistic regression.

## Overview

The classifier predicts:

- `0` = negative
- `1` = positive

It supports:

- `TRIVIAL` baseline
- `PERCEPTRON`
- `LR` (logistic regression)

Feature options:

- `UNIGRAM`
- `BIGRAM`
- `BETTER`

## Files

- `sentiment_classifier.py`  
  Main entry point for training, evaluation, and test prediction output.

- `models.py`  
  Contains the feature extractors, classifiers, and training code.

- `sentiment_data.py`  
  Reads and writes sentiment datasets.

- `utils.py`  
  Helper utilities, including the `Indexer`.

- `data/train.txt`  
  Training set.

- `data/dev.txt`  
  Development set.

- `data/test-blind.txt`  
  Blind test set.

## Implemented Models

### Perceptron

The perceptron model is implemented with:

- shuffled training each epoch
- sparse feature vectors using `Counter`
- averaged weights for better generalization

### Logistic Regression

The logistic regression model is trained with stochastic gradient descent using:

- sigmoid-based probability updates
- sparse feature vectors
- a decaying learning rate

## Feature Extractors

### Unigram Features

The unigram extractor:

- lowercases tokens
- adds a bias feature
- uses binary word-presence features

Example feature names:

- `BIAS`
- `UNI=great`
- `UNI=boring`

### Bigram Features

The bigram extractor:

- lowercases tokens
- adds adjacent word-pair features
- includes a bias feature

Example feature names:

- `BI=very|good`
- `BI=not|funny`

### Better Features

The better feature extractor includes:

- TF-IDF-style weighting
- lowercasing
- negation marking
- rare-word filtering
- stopword filtering
- emphasis signals such as exclamation marks and all-caps
- first-word feature

Example feature names:

- `TFIDF=amazing`
- `TFIDF=good_NEG`
- `HAS_EXCLAMATION`
- `ALL_CAPS`
- `FIRST=this`

## Dataset Format

Training and development data use the format:

```text
<label>\t<tokenized sentence>
