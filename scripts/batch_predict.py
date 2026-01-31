"""
Batch Prediction Script for Sentiment Analysis
Processes CSV file with text and adds sentiment predictions
"""
import os
import argparse
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from pathlib import Path
from tqdm import tqdm


def load_model(model_path):
    """
    Load trained model and tokenizer
    
    Args:
        model_path (str): Path to model directory
        
    Returns:
        tuple: (model, tokenizer)
    """
    print(f"Loading model from {model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    
    # Set to evaluation mode
    model.eval()
    
    # Use GPU if available
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    print(f"Model loaded on {device}")
    
    return model, tokenizer, device


def predict_sentiment(texts, model, tokenizer, device, batch_size=32, max_length=512):
    """
    Predict sentiment for a list of texts
    
    Args:
        texts (list): List of text strings
        model: Trained model
        tokenizer: Tokenizer
        device: torch device
        batch_size (int): Batch size for prediction
        max_length (int): Maximum sequence length
        
    Returns:
        tuple: (sentiments, confidences)
    """
    sentiments = []
    confidences = []
    
    # Process in batches
    for i in tqdm(range(0, len(texts), batch_size), desc="Predicting"):
        batch_texts = texts[i:i + batch_size]
        
        # Tokenize
        inputs = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors='pt'
        )
        
        # Move to device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        # Predict
        with torch.no_grad():
            outputs = model(**inputs)
            predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
        
        # Get sentiment and confidence
        for pred in predictions:
            confidence, sentiment_idx = torch.max(pred, dim=0)
            sentiment = 'positive' if sentiment_idx.item() == 1 else 'negative'
            sentiments.append(sentiment)
            confidences.append(confidence.item())
    
    return sentiments, confidences


def batch_predict(
    input_file,
    output_file,
    model_path='model_output',
    batch_size=32,
    max_length=512
):
    """
    Run batch predictions on CSV file
    
    Args:
        input_file (str): Path to input CSV with 'text' column
        output_file (str): Path to output CSV
        model_path (str): Path to trained model
        batch_size (int): Batch size for prediction
        max_length (int): Maximum sequence length
    """
    print("="*50)
    print("BATCH SENTIMENT PREDICTION")
    print("="*50)
    
    # Load input data
    print(f"\nLoading data from {input_file}...")
    df = pd.read_csv(input_file)
    
    if 'text' not in df.columns:
        raise ValueError("Input CSV must have a 'text' column")
    
    print(f"Found {len(df)} texts to process")
    
    # Load model
    model, tokenizer, device = load_model(model_path)
    
    # Run predictions
    print("\nRunning predictions...")
    sentiments, confidences = predict_sentiment(
        df['text'].tolist(),
        model,
        tokenizer,
        device,
        batch_size=batch_size,
        max_length=max_length
    )
    
    # Add predictions to dataframe
    df['predicted_sentiment'] = sentiments
    df['confidence'] = confidences
    
    # Create output directory if needed
    Path(os.path.dirname(output_file)).mkdir(parents=True, exist_ok=True)
    
    # Save results
    df.to_csv(output_file, index=False)
    
    print(f"\n✓ Predictions saved to {output_file}")
    print(f"\nPrediction summary:")
    print(df['predicted_sentiment'].value_counts())
    print(f"\nAverage confidence: {df['confidence'].mean():.4f}")
    
    print("\n" + "="*50)
    print("BATCH PREDICTION COMPLETE!")
    print("="*50)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Run batch predictions on CSV file')
    parser.add_argument('--input-file', type=str, required=True,
                        help='Path to input CSV file with text column')
    parser.add_argument('--output-file', type=str, required=True,
                        help='Path to output CSV file')
    parser.add_argument('--model-path', type=str, default='model_output',
                        help='Path to trained model directory')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Batch size for prediction')
    parser.add_argument('--max-length', type=int, default=512,
                        help='Maximum sequence length')
    
    args = parser.parse_args()
    
    batch_predict(
        input_file=args.input_file,
        output_file=args.output_file,
        model_path=args.model_path,
        batch_size=args.batch_size,
        max_length=args.max_length
    )
