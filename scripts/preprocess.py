"""
Data Preprocessing Script for Sentiment Analysis
Loads IMDB dataset, cleans text, and splits into train/test sets
"""
import os
import re
import pandas as pd
from datasets import load_dataset
import argparse
from pathlib import Path


def clean_text(text):
    """
    Clean text by removing URLs, HTML tags, special characters
    
    Args:
        text (str): Raw text to clean
        
    Returns:
        str: Cleaned text
    """
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # Remove HTML tags
    text = re.sub(r'<.*?>', '', text)
    
    # Remove special characters but keep basic punctuation
    text = re.sub(r'[^\w\s.,!?-]', '', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text


def load_and_preprocess_data(output_dir='data/processed', test_size=0.2, max_samples=None):
    """
    Load IMDB dataset from Hugging Face and preprocess
    
    Args:
        output_dir (str): Directory to save processed data
        test_size (float): Proportion of data for testing
        max_samples (int): Maximum samples to use (for faster testing)
    """
    print("Loading IMDB dataset from Hugging Face...")
    dataset = load_dataset('imdb')
    
    # Convert to pandas DataFrames
    train_data = pd.DataFrame(dataset['train'])
    test_data = pd.DataFrame(dataset['test'])
    
    print(f"Original train size: {len(train_data)}")
    print(f"Original test size: {len(test_data)}")
    
    # Limit samples if specified (useful for quick testing)
    if max_samples:
        train_data = train_data.sample(n=min(max_samples, len(train_data)), random_state=42)
        test_data = test_data.sample(n=min(max_samples // 4, len(test_data)), random_state=42)
        print(f"Limited to {len(train_data)} train and {len(test_data)} test samples")
    
    # Clean the text
    print("Cleaning text data...")
    train_data['text'] = train_data['text'].apply(clean_text)
    test_data['text'] = test_data['text'].apply(clean_text)
    
    # Remove empty texts
    train_data = train_data[train_data['text'].str.len() > 0]
    test_data = test_data[test_data['text'].str.len() > 0]
    
    # Keep only text and label columns
    train_data = train_data[['text', 'label']]
    test_data = test_data[['text', 'label']]
    
    # Create output directory if it doesn't exist
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Save to CSV
    train_path = os.path.join(output_dir, 'train.csv')
    test_path = os.path.join(output_dir, 'test.csv')
    
    train_data.to_csv(train_path, index=False)
    test_data.to_csv(test_path, index=False)
    
    print(f"\nPreprocessing complete!")
    print(f"Train data saved to: {train_path} ({len(train_data)} samples)")
    print(f"Test data saved to: {test_path} ({len(test_data)} samples)")
    print(f"\nLabel distribution (train):")
    print(train_data['label'].value_counts())
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Preprocess IMDB dataset for sentiment analysis')
    parser.add_argument('--output-dir', type=str, default='data/processed',
                        help='Output directory for processed data')
    parser.add_argument('--max-samples', type=int, default=None,
                        help='Maximum number of samples to use (for testing)')
    
    args = parser.parse_args()
    
    load_and_preprocess_data(
        output_dir=args.output_dir,
        max_samples=args.max_samples
    )
