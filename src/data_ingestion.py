import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
import yaml

def load_data(url: str) -> pd.DataFrame:
    """
    Load data from a given URL and return a pandas DataFrame.

    Args:
        url (str): The URL of the dataset to load.

    Returns:
        pd.DataFrame: A pandas DataFrame containing the loaded data.
    """
    try:
        df = pd.read_csv(url)
        return df
    except Exception as e:
        print(f"Error loading data from {url}: {e}")
        raise

def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Preprocess the data by handling missing values and encoding categorical variables.

    Args:
        df (pd.DataFrame): The input DataFrame to preprocess.

    Returns: pd.DataFrame: A preprocessed DataFrame ready for modeling.
    """
    try:
        df.drop(columns=['tweet_id'], inplace=True)
        df = df[df['sentiment'].isin(['happiness', 'sadness'])]
        df['sentiment'] = df['sentiment'].replace({'happiness': 1, 'sadness': 0}, inplace=True)
        return df
    except Exception as e:
        print(f"Error preprocessing data: {e}")
        raise

def save_data(train_data: pd.DataFrame, test_data: pd.DataFrame , output_path: str) -> None:
    """
    Save the preprocessed DataFrame to a specified output path.

    Args:
        df (pd.DataFrame): The DataFrame to save.
        output_path (str): The file path where the DataFrame should be saved.

    Returns:
        None
    """
    try:
        data_path = os.path.join(output_path, 'raw')
        os.makedirs(data_path, exist_ok=True)
        train_data.to_csv(os.path.join(data_path, 'train_data.csv'), index=False)
        test_data.to_csv(os.path.join(data_path, 'test_data.csv'), index=False)
    except Exception as e:
        print(f"Error saving data to {output_path}: {e}")
        raise

def main():
    try:
        df = load_data(url='https://raw.githubusercontent.com/entbappy/Branching-tutorial/refs/heads/master/tweet_emotions.csv')
        final_df = preprocess_data(df)
        train_data, test_data = train_test_split(final_df, test_size=0.2, random_state=42)
        save_data(train_data, test_data, output_path='data')
    except Exception as e:
        print(f"Error in main function: {e}")
        raise

if __name__ == "__main__":
    main()