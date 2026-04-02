import numpy as np
import pandas as pd
import re
import os
import nltk
import string
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer, SnowballStemmer

train_data = pd.read_csv('data/raw/train_data.csv')
test_data = pd.read_csv('data/raw/test_data.csv')

nltk.download('stopwords')
nltk.download('wordnet')

#Text preprocessing functions
def stop_word_removal(text):
    stop_words = set(stopwords.words('english'))
    return ' '.join([word for word in text.split() if word not in stop_words])
def lemmatization(text):
    lemmatizer = WordNetLemmatizer()
    return ' '.join([lemmatizer.lemmatize(word) for word in text.split()])
def stemming(text):
    stemmer = SnowballStemmer('english')
    return ' '.join([stemmer.stem(word) for word in text.split()])
def remove_punctuation(text):
    return text.translate(str.maketrans('', '', string.punctuation))
def remove_urls(text):
    return re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
def remove_numbers(text):
    return re.sub(r'\d+', '', text)
def remove_small_sentences(text):
    return ' '.join([sentence for sentence in text.split('. ') if len(sentence) > 3])
def lowercase(text):
    text = text.split()
    return ' '.join([word.lower() for word in text])

def normalize_text(df):
    df['content'] = df['content'].apply(lowercase)
    df['content'] = df['content'].apply(remove_urls)
    df['content'] = df['content'].apply(remove_numbers)
    df['content'] = df['content'].apply(remove_punctuation)
    df['content'] = df['content'].apply(remove_small_sentences)
    df['content'] = df['content'].apply(stop_word_removal)
    df['content'] = df['content'].apply(lemmatization)
    df['content'] = df['content'].apply(stemming)
    return df

train_data = normalize_text(train_data)
test_data = normalize_text(test_data)

data_path = os.path.join('data', 'processed')
os.makedirs(data_path, exist_ok=True)
train_data.to_csv(os.path.join(data_path, 'train_data.csv'), index=False)
test_data.to_csv(os.path.join(data_path, 'test_data.csv'), index=False)