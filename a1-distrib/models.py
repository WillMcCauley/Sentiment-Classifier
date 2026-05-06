# models.py

from sentiment_data import *
from utils import *

from collections import Counter
import math
import random


NEGATION_WORDS = {
    "not", "no", "never", "n't", "cannot", "can't", "won't", "don't",
    "didn't", "doesn't", "isn't", "wasn't", "weren't", "shouldn't",
    "wouldn't", "couldn't", "hasn't", "haven't", "hadn't", "nor",
}
NEGATION_ENDERS = {".", "!", "?", ",", ";", ":"}
COMMON_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
    "has", "he", "her", "his", "i", "if", "in", "into", "is", "it", "its",
    "of", "on", "or", "she", "that", "the", "their", "there", "they", "this",
    "to", "was", "we", "were", "will", "with", "you", "your",
}


def _normalize_word(word: str) -> str:
    return word.lower()


def _is_punctuation_token(token: str) -> bool:
    return all(ch in ".,!?;:-()[]{}'\"" for ch in token)


def _contains_sentence_ending_punct(token: str) -> bool:
    return any(ch in token for ch in NEGATION_ENDERS)


def _dot_product(weights: List[float], feats: Counter) -> float:
    score = 0.0
    for idx, value in feats.items():
        if idx < len(weights):
            score += weights[idx] * value
    return score


def _sigmoid(score: float) -> float:
    if score >= 0:
        z = math.exp(-score)
        return 1.0 / (1.0 + z)
    z = math.exp(score)
    return z / (1.0 + z)


def _finalize_average(weights: List[float], totals: List[float], timestamps: List[int], step: int) -> List[float]:
    if step == 0:
        return weights
    averaged = [0.0 for _ in range(len(weights))]
    for i in range(len(weights)):
        totals[i] += (step - timestamps[i]) * weights[i]
        averaged[i] = totals[i] / float(step)
    return averaged


class FeatureExtractor(object):
    """
    Feature extraction base type. Takes a sentence and returns an indexed list of features.
    """
    def get_indexer(self):
        raise Exception("Don't call me, call my subclasses")

    def extract_features(self, sentence: List[str], add_to_indexer: bool=False) -> Counter:
        """
        Extract features from a sentence represented as a list of words. Includes a flag add_to_indexer to
        :param sentence: words in the example to featurize
        :param add_to_indexer: True if we should grow the dimensionality of the featurizer if new features are encountered.
        At test time, any unseen features should be discarded, but at train time, we probably want to keep growing it.
        :return: A feature vector. We suggest using a Counter[int], which can encode a sparse feature vector (only
        a few indices have nonzero value) in essentially the same way as a map. However, you can use whatever data
        structure you prefer, since this does not interact with the framework code.
        """
        raise Exception("Don't call me, call my subclasses")

    def prepare(self, train_exs: List[SentimentExample]):
        """
        Optional hook for corpus-level statistics.
        """
        return


class UnigramFeatureExtractor(FeatureExtractor):
    """
    Extracts unigram bag-of-words features from a sentence. It's up to you to decide how you want to handle counts
    and any additional preprocessing you want to do.
    """
    def __init__(self, indexer: Indexer):
        self.indexer = indexer

    def get_indexer(self):
        return self.indexer

    def extract_features(self, sentence: List[str], add_to_indexer: bool=False) -> Counter:
        feats = Counter()
        bias_idx = self.indexer.add_and_get_index("BIAS", add_to_indexer)
        if bias_idx != -1:
            feats[bias_idx] = 1.0
        for word in sentence:
            token = _normalize_word(word)
            feat_name = "UNI=" + token
            feat_idx = self.indexer.add_and_get_index(feat_name, add_to_indexer)
            if feat_idx != -1:
                feats[feat_idx] = 1.0
        return feats


class BigramFeatureExtractor(FeatureExtractor):
    """
    Bigram feature extractor analogous to the unigram one.
    """
    def __init__(self, indexer: Indexer):
        self.indexer = indexer

    def get_indexer(self):
        return self.indexer

    def extract_features(self, sentence: List[str], add_to_indexer: bool=False) -> Counter:
        feats = Counter()
        bias_idx = self.indexer.add_and_get_index("BIAS", add_to_indexer)
        if bias_idx != -1:
            feats[bias_idx] = 1.0
        normalized = [_normalize_word(word) for word in sentence]
        for i in range(len(normalized) - 1):
            feat_name = "BI=" + normalized[i] + "|" + normalized[i + 1]
            feat_idx = self.indexer.add_and_get_index(feat_name, add_to_indexer)
            if feat_idx != -1:
                feats[feat_idx] += 1.0
        return feats


class BetterFeatureExtractor(FeatureExtractor):
    """
    Better feature extractor...try whatever you can think of!
    """
    def __init__(self, indexer: Indexer):
        self.indexer = indexer
        self.min_freq = 2
        self.doc_count = 0
        self.term_freq = Counter()
        self.doc_freq = Counter()

    def get_indexer(self):
        return self.indexer

    def prepare(self, train_exs: List[SentimentExample]):
        self.doc_count = len(train_exs)
        for ex in train_exs:
            tokens = self._negation_transform(ex.words)
            seen = set()
            for token in tokens:
                if token in COMMON_STOPWORDS or _is_punctuation_token(token):
                    continue
                self.term_freq[token] += 1
                if token not in seen:
                    self.doc_freq[token] += 1
                    seen.add(token)

    def _negation_transform(self, sentence: List[str]) -> List[str]:
        transformed = []
        negated = False
        for raw_word in sentence:
            token = _normalize_word(raw_word)
            if token in NEGATION_WORDS or token.endswith("n't"):
                transformed.append(token)
                negated = True
            else:
                transformed.append(token + "_NEG" if negated else token)
            if _contains_sentence_ending_punct(token):
                negated = False
        return transformed

    def extract_features(self, sentence: List[str], add_to_indexer: bool=False) -> Counter:
        feats = Counter()
        bias_idx = self.indexer.add_and_get_index("BIAS", add_to_indexer)
        if bias_idx != -1:
            feats[bias_idx] = 1.0

        tokens = self._negation_transform(sentence)
        raw_counts = Counter()
        exclamation_count = 0
        all_caps_count = 0

        for token in tokens:
            if "!" in token:
                exclamation_count += token.count("!")
            if len(token) > 1 and token.isupper():
                all_caps_count += 1
            if token in COMMON_STOPWORDS or _is_punctuation_token(token):
                continue
            if self.term_freq and self.term_freq[token] < self.min_freq:
                continue
            raw_counts[token] += 1

        for token, count in raw_counts.items():
            df = self.doc_freq[token] if self.doc_freq[token] > 0 else 1
            idf = math.log((1.0 + self.doc_count) / (1.0 + df)) + 1.0 if self.doc_count > 0 else 1.0
            value = (1.0 + math.log(count)) * idf
            feat_idx = self.indexer.add_and_get_index("TFIDF=" + token, add_to_indexer)
            if feat_idx != -1:
                feats[feat_idx] = value

        if exclamation_count > 0:
            feat_idx = self.indexer.add_and_get_index("HAS_EXCLAMATION", add_to_indexer)
            if feat_idx != -1:
                feats[feat_idx] = min(3.0, float(exclamation_count))
        if all_caps_count > 0:
            feat_idx = self.indexer.add_and_get_index("ALL_CAPS", add_to_indexer)
            if feat_idx != -1:
                feats[feat_idx] = min(2.0, float(all_caps_count))
        if len(sentence) > 0:
            first_word = _normalize_word(sentence[0])
            feat_idx = self.indexer.add_and_get_index("FIRST=" + first_word, add_to_indexer)
            if feat_idx != -1:
                feats[feat_idx] = 1.0
        return feats


class SentimentClassifier(object):
    """
    Sentiment classifier base type
    """
    def predict(self, sentence: List[str]) -> int:
        """
        :param sentence: words (List[str]) in the sentence to classify
        :return: Either 0 for negative class or 1 for positive class
        """
        raise Exception("Don't call me, call my subclasses")


class TrivialSentimentClassifier(SentimentClassifier):
    """
    Sentiment classifier that always predicts the positive class.
    """
    def predict(self, sentence: List[str]) -> int:
        return 1


class PerceptronClassifier(SentimentClassifier):
    """
    Implement this class -- you should at least have init() and implement the predict method from the SentimentClassifier
    superclass. Hint: you'll probably need this class to wrap both the weight vector and featurizer -- feel free to
    modify the constructor to pass these in.
    """
    def __init__(self, weights: List[float], feat_extractor: FeatureExtractor):
        self.weights = weights
        self.feat_extractor = feat_extractor

    def predict(self, sentence: List[str]) -> int:
        feats = self.feat_extractor.extract_features(sentence, False)
        return 1 if _dot_product(self.weights, feats) >= 0.0 else 0


class LogisticRegressionClassifier(SentimentClassifier):
    """
    Implement this class -- you should at least have init() and implement the predict method from the SentimentClassifier
    superclass. Hint: you'll probably need this class to wrap both the weight vector and featurizer -- feel free to
    modify the constructor to pass these in.
    """
    def __init__(self, weights: List[float], feat_extractor: FeatureExtractor):
        self.weights = weights
        self.feat_extractor = feat_extractor

    def predict(self, sentence: List[str]) -> int:
        feats = self.feat_extractor.extract_features(sentence, False)
        return 1 if _dot_product(self.weights, feats) >= 0.0 else 0


def train_perceptron(train_exs: List[SentimentExample], feat_extractor: FeatureExtractor) -> PerceptronClassifier:
    """
    Train a classifier with the perceptron.
    :param train_exs: training set, List of SentimentExample objects
    :param feat_extractor: feature extractor to use
    :return: trained PerceptronClassifier model
    """
    random.seed(0)
    train_features = [feat_extractor.extract_features(ex.words, add_to_indexer=True) for ex in train_exs]
    weights = [0.0 for _ in range(len(feat_extractor.get_indexer()))]
    totals = [0.0 for _ in range(len(weights))]
    timestamps = [0 for _ in range(len(weights))]

    epochs = 12
    step = 0
    for epoch in range(epochs):
        learning_rate = 1.0 / math.sqrt(epoch + 1.0)
        order = list(range(len(train_exs)))
        random.shuffle(order)
        for i in order:
            step += 1
            feats = train_features[i]
            gold = 1 if train_exs[i].label == 1 else -1
            score = _dot_product(weights, feats)
            if gold * score <= 0.0:
                for feat_idx, value in feats.items():
                    totals[feat_idx] += (step - timestamps[feat_idx]) * weights[feat_idx]
                    timestamps[feat_idx] = step
                    weights[feat_idx] += learning_rate * gold * value

    averaged_weights = _finalize_average(weights, totals, timestamps, max(step, 1))
    return PerceptronClassifier(averaged_weights, feat_extractor)


def train_logistic_regression(train_exs: List[SentimentExample], feat_extractor: FeatureExtractor) -> LogisticRegressionClassifier:
    """
    Train a logistic regression model.
    :param train_exs: training set, List of SentimentExample objects
    :param feat_extractor: feature extractor to use
    :return: trained LogisticRegressionClassifier model
    """
    random.seed(0)
    train_features = [feat_extractor.extract_features(ex.words, add_to_indexer=True) for ex in train_exs]
    weights = [0.0 for _ in range(len(feat_extractor.get_indexer()))]

    epochs = 30
    initial_learning_rate = 0.15
    for epoch in range(epochs):
        learning_rate = initial_learning_rate / (1.0 + 0.08 * epoch)
        order = list(range(len(train_exs)))
        random.shuffle(order)
        for i in order:
            feats = train_features[i]
            gold = float(train_exs[i].label)
            score = _dot_product(weights, feats)
            pred = _sigmoid(score)
            error = gold - pred
            for feat_idx, value in feats.items():
                weights[feat_idx] += learning_rate * error * value

    return LogisticRegressionClassifier(weights, feat_extractor)


def train_model(args, train_exs: List[SentimentExample], dev_exs: List[SentimentExample]) -> SentimentClassifier:
    """
    Main entry point for your modifications. Trains and returns one of several models depending on the args
    passed in from the main method. You may modify this function, but probably will not need to.
    :param args: args bundle from sentiment_classifier.py
    :param train_exs: training set, List of SentimentExample objects
    :param dev_exs: dev set, List of SentimentExample objects. You can use this for validation throughout the training
    process, but you should *not* directly train on this data.
    :return: trained SentimentClassifier model, of whichever type is specified
    """
    # Initialize feature extractor
    if args.model == "TRIVIAL":
        feat_extractor = None
    elif args.feats == "UNIGRAM":
        feat_extractor = UnigramFeatureExtractor(Indexer())
    elif args.feats == "BIGRAM":
        feat_extractor = BigramFeatureExtractor(Indexer())
    elif args.feats == "BETTER":
        feat_extractor = BetterFeatureExtractor(Indexer())
    else:
        raise Exception("Pass in UNIGRAM, BIGRAM, or BETTER to run the appropriate system")

    if feat_extractor is not None:
        feat_extractor.prepare(train_exs)

    # Train the model
    if args.model == "TRIVIAL":
        model = TrivialSentimentClassifier()
    elif args.model == "PERCEPTRON":
        model = train_perceptron(train_exs, feat_extractor)
    elif args.model == "LR":
        model = train_logistic_regression(train_exs, feat_extractor)
    else:
        raise Exception("Pass in TRIVIAL, PERCEPTRON, or LR to run the appropriate system")
    return model
