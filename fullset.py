import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from prettytable import PrettyTable

from wordcloud import WordCloud, STOPWORDS
import re
import string
from collections import Counter

from sklearn.preprocessing import LabelBinarizer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
from nltk.stem.porter import PorterStemmer

def preprocess(text):
    lematizer = WordNetLemmatizer()
    text = re.sub(re.compile('<.*?>'), '', text)  # remove html tags
    text = re.sub('[^A-Za-z0-9]+', ' ', text)
    text = text.lower()
    tokens = word_tokenize(text)
    filtered = [word for word in tokens if word not in stopwords.words('english')]
    lematoks = [lematizer.lemmatize(token) for token in filtered]
    processed_text = ' '.join(lematoks)

    return processed_text

def wordcloud(data, top_num=100):
    cloud = WordCloud(background_color='white', max_words=top_num, width=3000, height=2000)
    cloud.generate(' '.join(text for text in data.loc[:, 'clean_text']))
    plt.figure(figsize=(10, 8))
    plt.title('Top 100 words')
    plt.axis('off')
    plt.imshow(cloud)
    plt.show()
    return

def frequency(data, top_num=100):
    data['clean_tmp'] = data['clean_text'].apply(lambda x: str(x).split())
    top = Counter([word for sublist in data['clean_tmp'] for word in sublist])
    tmp = pd.DataFrame(top.most_common(top_num), columns=['word', 'frequency'])
    tmp.style.background_gradient(cmap='Blues')
    return tmp

noun_tags = ['NN', 'NNS', 'NNP', 'NNPS']
noun_adj_tags = ['NN', 'NNS', 'NNP', 'NNPS', 'JJ', 'JJR', 'JJS']


trueData = pd.read_csv("D:/Docs/Development/NLP/Assignment_One/nlp_assignmet_one/archive/true.csv")
trueData['label'] = 1
trueSample = trueData[:int(len(trueData) * 0.1)]
trueData['clean_text'] = trueData['text'].apply(preprocess)
#trueSample['clean_text'] = trueSample['text'].apply(preprocess)

fakeData = pd.read_csv("D:/Docs/Development/NLP/Assignment_One/nlp_assignmet_one/archive/fake.csv")
fakeData['label'] = 0
fakeSample = fakeData[:int(len(fakeData) * 0.1)]
#fakeSample['clean_text'] = fakeSample['text'].apply(preprocess)
fakeData['clean_text'] = fakeData['text'].apply(preprocess)

wordcloud(fakeData)
fakeFreq = frequency(fakeData)
trueFreq = frequency(trueData)

allData = pd.concat([trueData, fakeData])
#allData = pd.concat([trueSample,fakeSample])

text_data = allData.copy()
y = text_data['label'].values
text_data.drop(['label'], axis=1, inplace=True)

X_train, X_test, y_train, y_test = train_test_split(text_data, y, test_size=0.3, stratify=y, shuffle=True)

print("Train data: ", X_train.shape, y_train.shape)
print("Test data: ", X_test.shape, y_test.shape)

vect = CountVectorizer(min_df=10)
tfidfVect = TfidfVectorizer(min_df=10)

X_train_vec_tf = vect.fit_transform(X_train['clean_text'])
X_test_vec_tf = vect.transform(X_test['clean_text'])

X_train_vec_tfidf = tfidfVect.fit_transform(X_train['clean_text'])
X_test_vec_tfidf = tfidfVect.transform(X_test['clean_text'])

# TF NB
bayes_clf = MultinomialNB()
bayes_clf.fit(X_train_vec_tf, y_train)

y_pred = bayes_clf.predict(X_test_vec_tf)
accuracy_stop_naive_tf = accuracy_score(y_test, y_pred)
print("Accuracy: ", accuracy_stop_naive_tf)

nbcm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5, 3))
sns.heatmap(nbcm, annot=True, fmt='d', cmap='Blues')
plt.title('Naive Bayes TF Confusion Matrix')
plt.savefig('Naive_Bayes_TF_Confusion_Matrix.png')

## TFIDF NB
bayes_clf = MultinomialNB()
bayes_clf.fit(X_train_vec_tfidf, y_train)
y_pred = bayes_clf.predict(X_test_vec_tfidf)
accuracy_stop_naive_tfidf = accuracy_score(y_test, y_pred)
print("Accuracy: ", accuracy_stop_naive_tfidf) 

nbcm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5, 3))
sns.heatmap(nbcm, annot=True, fmt='d', cmap='Blues')
plt.title('Naive Bayes TFIDF Confusion Matrix')
plt.savefig('Naive_Bayes_TFIDF_Confusion_Matrix.png')

# TF LR
lrclf = LogisticRegression(penalty='l2', max_iter=1000)
lrclf.fit(X_train_vec_tf, y_train)

y_pred = lrclf.predict(X_test_vec_tf)
accuracy_stop_log_tf = accuracy_score(y_test, y_pred)
print("Accuracy: ", accuracy_stop_log_tf)
lr_cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5, 3))
sns.heatmap(lr_cm, annot=True, fmt='d', cmap='Blues')
plt.title('Logistic Regression TF Confusion Matrix')
plt.savefig('LR_TF_Confusion_Matrix.png')


## TFIDF LR
lrclf = LogisticRegression(penalty='l2', max_iter=1000)
lrclf.fit(X_train_vec_tfidf, y_train)

y_pred = lrclf.predict(X_test_vec_tfidf)
accuracy_stop_log_tfidf = accuracy_score(y_test, y_pred)
print("Accuracy: ", accuracy_stop_log_tfidf)

lr_cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5, 3))
sns.heatmap(lr_cm, annot=True, fmt='d', cmap='Blues')
plt.title('Logistic Regression TFIDF Confusion Matrix')
plt.savefig('LR_TFIDF_Confusion_Matrix.png')

#POS Tagging

def data_processing_pos_tag(text, tags):
    lemmatizer = WordNetLemmatizer()

    text = re.sub(re.compile('<.*?>'), '', text)  
    text = re.sub('[^A-Za-z0-9]+', ' ', text)
    text = text.lower()

    tokens = word_tokenize(text)

    text = nltk.pos_tag(tokens)
    text = [word[0] for word in text if word[1] in tags]
    text = [lemmatizer.lemmatize(token) for token in text]

    processed_text = ' '.join(text)
    return processed_text

def vectorize(train, test, col):
    vect = CountVectorizer(min_df=10)
    tfidfVect = TfidfVectorizer(min_df=10)

    X_train_vec_tf = vect.fit_transform(train[col])
    X_test_vec_tf = vect.transform(test[col])

    X_train_vec_tfidf = tfidfVect.fit_transform(train[col])
    X_test_vec_tfidf = tfidfVect.transform(test[col])

    return X_train_vec_tf, X_test_vec_tf, X_train_vec_tfidf, X_test_vec_tfidf


def model_run(model, X_train, y_train, X_test, y_test):
    if model == 'nb':
        clf = MultinomialNB()
    elif model == 'lr':
        clf = LogisticRegression(penalty='l2', max_iter=1000)
    
    clf.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    return accuracy, cm

X_train_pos = X_train.copy()
X_test_pos = X_test.copy()

X_train_pos['noun_text'] = X_train['text'].apply(lambda x: data_processing_pos_tag(x, noun_tags))
X_test_pos['noun_text'] = X_test['text'].apply(lambda x: data_processing_pos_tag(x, noun_tags))
X_train_pos['noun_adj_text'] = X_train['text'].apply(lambda x: data_processing_pos_tag(x, noun_adj_tags))
X_test_pos['noun_adj_text'] = X_test['text'].apply(lambda x: data_processing_pos_tag(x, noun_adj_tags))

X_train_noun_tf, X_test_noun_tf, X_train_noun_tfidf, X_test_noun_tfidf = vectorize(X_train_pos, X_test_pos, 'noun_text')
X_train_noun_adj_tf, X_test_noun_adj_tf, X_train_noun_adj_tfidf, X_test_noun_adj_tfidf = vectorize(X_train_pos, X_test_pos, 'noun_adj_text')

X_train_pos.reset_index(inplace=True)

accuracy_noun_naive_tf, cm_noun_naive_tf = model_run('nb', X_train_noun_tf, y_train, X_test_noun_tf, y_test)
accuracy_noun_log_tf, cm_noun_log_tf = model_run('lr', X_train_noun_tf, y_train, X_test_noun_tf, y_test)

accuracy_noun_naive_tfidf, cm_noun_naive_tfidf = model_run('nb', X_train_noun_tfidf, y_train, X_test_noun_tfidf, y_test)
accuracy_noun_log_tfidf, cm_noun_log_tfidf = model_run('lr', X_train_noun_tfidf, y_train, X_test_noun_tfidf, y_test)

accuracy_noun_adj_naive_tf, cm_noun_adj_naive_tf = model_run('nb', X_train_noun_adj_tf, y_train, X_test_noun_adj_tf, y_test)
accuracy_noun_adj_log_tf, cm_noun_adj_log_tf = model_run('lr', X_train_noun_adj_tf, y_train, X_test_noun_adj_tf, y_test)

accuracy_noun_adj_naive_tfidf, cm_noun_adj_naive_tfidf = model_run('nb', X_train_noun_adj_tfidf, y_train, X_test_noun_adj_tfidf, y_test)
accuracy_noun_adj_log_tfidf, cm_noun_adj_log_tfidf = model_run('lr', X_train_noun_adj_tfidf, y_train, X_test_noun_adj_tfidf, y_test)

x = PrettyTable()
x.field_names = ['Vectorizer', 'Filtering', 'Model','Accuracy']
x.add_row(['TF', 'stop_words', 'Naive Bayes', accuracy_stop_naive_tf])
x.add_row(['TF', 'stop_words', 'Logistic Regression', accuracy_stop_log_tf])
x.add_row(['TFIDF', 'stop_words', 'Naive Bayes', accuracy_stop_naive_tfidf])
x.add_row(['TFIDF', 'stop_words', 'Logistic Regression', accuracy_stop_log_tfidf])
x.add_row(['TF', 'noun', 'Naive Bayes', accuracy_noun_naive_tf])
x.add_row(['TF', 'noun', 'Logistic Regression', accuracy_noun_log_tf])
x.add_row(['TFIDF', 'noun', 'Naive Bayes', accuracy_noun_naive_tfidf])
x.add_row(['TFIDF', 'noun', 'Logistic Regression', accuracy_noun_log_tfidf])
x.add_row(['TF', 'noun_adj', 'Naive Bayes', accuracy_noun_adj_naive_tf])
x.add_row(['TF', 'noun_adj', 'Logistic Regression', accuracy_noun_adj_log_tf])
x.add_row(['TFIDF', 'noun_adj', 'Naive Bayes', accuracy_noun_adj_naive_tfidf])
x.add_row(['TFIDF', 'noun_adj', 'Logistic Regression', accuracy_noun_adj_log_tfidf])
print(x)