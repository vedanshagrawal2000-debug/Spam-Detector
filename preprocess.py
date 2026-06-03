# preprocess.py
# Responsible for loading and preparing the dataset

import pandas as pd

def load_data(filepath='spam.csv'):
    """Load CSV file and prepare labels"""
    df = pd.read_csv(filepath, encoding='latin-1')
    df = df[['v1', 'v2']]
    df.columns = ['label', 'message']
    df['label'] = df['label'].map({'spam': 1, 'ham': 0})
    return df