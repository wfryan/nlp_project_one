import nltk
import pandas as pd
import numpy as np

from nltk.sentiment.vader import SentimentIntensityAnalyzer

from nltk.corpus import stopwords

from nltk.tokenize import word_tokenize

from nltk.stem import WordNetLemmatizer

def preprocess(text):
    tokens = word_tokenize(text.lower())

    filtered = [token for token in tokens if token not in stopwords.words('english')]

    lematizer = WordNetLemmatizer()

    lematoks = [lematizer.lemmatize(token) for token in filtered]

    processed_text = ' '.join(lematoks)
    return processed_text
