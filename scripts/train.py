"""
Model Training Script for Sentiment Analysis
Fine-tunes BERT model on preprocessed IMDB data
"""
import os
import json
import argparse
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
)
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
try:
    # Import datasets only when available / needed
    from datasets import Dataset
except Exception:
    Dataset = None


class SentimentDataset:
    """Custom dataset handler for sentiment analysis"""
    
    def __init__(self, texts, labels, tokenizer, max_length=512):
        self.encodings = tokenizer(
            texts.tolist(),
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors='pt'
        )
        self.labels = labels.tolist()
    
    def __getitem__(self, idx):
        item = {key: val[idx] for key, val in self.encodings.items()}
        item['labels'] = self.labels[idx]
        return item
    
    def __len__(self):
        return len(self.labels)


def compute_metrics(pred):
    """Compute evaluation metrics"""
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average='binary'
    )
    acc = accuracy_score(labels, preds)
    
    return {
        'accuracy': acc,
        'precision': precision,
        'recall': recall,
        'f1_score': f1
    }


def train_model(
    train_file='data/processed/train.csv',
    test_file='data/processed/test.csv',
    model_name='distilbert-base-uncased',
    output_dir='model_output',
    results_dir='results',
    num_epochs=3,
    batch_size=16,
    learning_rate=2e-5,
    max_length=512,
    fast_mode=False
):
    """
    Train sentiment analysis model
    
    Args:
        train_file (str): Path to training CSV
        test_file (str): Path to test CSV
        model_name (str): Hugging Face model name
        output_dir (str): Directory to save model
        results_dir (str): Directory to save results
        num_epochs (int): Number of training epochs
        batch_size (int): Training batch size
        learning_rate (float): Learning rate
        max_length (int): Maximum sequence length
        fast_mode (bool): Whether to run in fast mode
    """
    print("="*50)
    print("SENTIMENT ANALYSIS MODEL TRAINING")
    print("="*50)
    
    # Check env var too
    if not fast_mode:
        fast_mode = os.getenv('FAST_MODE', 'false').lower() in ('1','true','yes')
    
    # Load data
    print(f"\nLoading data from {train_file} and {test_file}...")
    train_df = pd.read_csv(train_file)
    test_df = pd.read_csv(test_file)
    
    print(f"Train samples: {len(train_df)}")
    print(f"Test samples: {len(test_df)}")

    print(f"Test samples: {len(test_df)}")

    # If fast mode is enabled, sample a small subset for quick runs
    if fast_mode:
        print("FAST_MODE enabled: sampling small subset for quick training")
        train_df = train_df.sample(n=min(2000, len(train_df)), random_state=42)
        test_df = test_df.sample(n=min(500, len(test_df)), random_state=42)
    
    # Load tokenizer and model
    print(f"\nLoading model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2
    )

    # Fast-mode: use a lightweight training loop on small subsets to avoid Trainer
    if fast_mode:
        print("FAST_MODE: preparing small in-memory datasets for quick training")
        # convert small pandas to lists and tokenize in batches
        train_texts = train_df['text'].tolist()
        train_labels = train_df['label'].tolist()
        test_texts = test_df['text'].tolist()
        test_labels = test_df['label'].tolist()

        # Simple PyTorch training loop
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model.to(device)
        model.train()

        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

        # Create a simple dataloader
        from torch.utils.data import DataLoader, TensorDataset
        def encode_texts(texts):
            enc = tokenizer(texts, truncation=True, padding=True, max_length=max_length, return_tensors='pt')
            return enc

        enc_train = encode_texts(train_texts)
        input_ids = enc_train['input_ids']
        attention_mask = enc_train['attention_mask']
        labels = torch.tensor(train_labels)

        dataset = TensorDataset(input_ids, attention_mask, labels)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        for epoch in range(num_epochs):
            print(f"Epoch {epoch+1}/{num_epochs}")
            for batch in loader:
                b_input_ids, b_attention_mask, b_labels = [t.to(device) for t in batch]
                outputs = model(input_ids=b_input_ids, attention_mask=b_attention_mask, labels=b_labels)
                loss = outputs.loss
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()

        model.eval()

        # Simple evaluation on test set
        enc_test = tokenizer(test_texts, truncation=True, padding=True, max_length=max_length, return_tensors='pt')
        with torch.no_grad():
            preds = model(input_ids=enc_test['input_ids'].to(device), attention_mask=enc_test['attention_mask'].to(device))
            logits = preds.logits.detach().cpu().numpy()
            pred_labels = logits.argmax(axis=-1)

        from sklearn.metrics import accuracy_score, precision_recall_fscore_support
        acc = accuracy_score(test_labels, pred_labels)
        precision, recall, f1, _ = precision_recall_fscore_support(test_labels, pred_labels, average='binary')

        eval_results = {
            'eval_accuracy': acc,
            'eval_precision': precision,
            'eval_recall': recall,
            'eval_f1_score': f1
        }

    else:
        # Prepare datasets (Trainer path)
        print("\nTokenizing data... (trainer path)")

        def tokenize_function(examples):
            return tokenizer(
                examples['text'],
                truncation=True,
                padding='max_length',
                max_length=max_length
            )

        train_dataset = Dataset.from_pandas(train_df)
        test_dataset = Dataset.from_pandas(test_df)

        train_dataset = train_dataset.map(tokenize_function, batched=True)
        test_dataset = test_dataset.map(tokenize_function, batched=True)

        train_dataset = train_dataset.rename_column("label", "labels")
        test_dataset = test_dataset.rename_column("label", "labels")

        # Set format for PyTorch
        train_dataset.set_format('torch', columns=['input_ids', 'attention_mask', 'labels'])
        test_dataset.set_format('torch', columns=['input_ids', 'attention_mask', 'labels'])
    
    # Training arguments
    # Training arguments
    # If not FAST_MODE, use Trainer for full runs
    if not fast_mode:
        from transformers import TrainingArguments, Trainer

        training_args = TrainingArguments(
            output_dir='./training_output',
            num_train_epochs=num_epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            learning_rate=learning_rate,
            weight_decay=0.01,
            logging_dir='./logs',
            logging_steps=100,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model='f1_score',
            warmup_steps=500,
            seed=42
        )

        # Initialize trainer
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=test_dataset,
            compute_metrics=compute_metrics
        )

        # Train model
        print("\nStarting training...")
        print(f"Epochs: {num_epochs}, Batch size: {batch_size}, Learning rate: {learning_rate}")

        trainer.train()

        # Evaluate
        print("\nEvaluating model...")
        eval_results = trainer.evaluate()
    
    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)
    for key, value in eval_results.items():
        print(f"{key}: {value:.4f}")
    
    # Save model and tokenizer
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    print(f"\nSaving model to {output_dir}...")
    
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    # Save metrics
    Path(results_dir).mkdir(parents=True, exist_ok=True)
    
    metrics = {
        'accuracy': float(eval_results['eval_accuracy']),
        'precision': float(eval_results['eval_precision']),
        'recall': float(eval_results['eval_recall']),
        'f1_score': float(eval_results['eval_f1_score'])
    }
    
    metrics_path = os.path.join(results_dir, 'metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved to {metrics_path}")
    
    # Save run summary
    run_summary = {
        'hyperparameters': {
            'model_name': model_name,
            'learning_rate': learning_rate,
            'batch_size': batch_size,
            'num_epochs': num_epochs
        },
        'final_metrics': {
            'accuracy': float(eval_results['eval_accuracy']),
            'f1_score': float(eval_results['eval_f1_score'])
        },
        'timestamp': datetime.now().isoformat()
    }
    
    summary_path = os.path.join(results_dir, 'run_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(run_summary, f, indent=2)
    print(f"Run summary saved to {summary_path}")
    
    print("\n" + "="*50)
    print("TRAINING COMPLETE!")
    print("="*50)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train sentiment analysis model')
    parser.add_argument('--train-file', type=str, default='data/processed/train.csv',
                        help='Path to training CSV file')
    parser.add_argument('--test-file', type=str, default='data/processed/test.csv',
                        help='Path to test CSV file')
    parser.add_argument('--model-name', type=str, default='distilbert-base-uncased',
                        help='Hugging Face model name')
    parser.add_argument('--output-dir', type=str, default='model_output',
                        help='Directory to save trained model')
    parser.add_argument('--results-dir', type=str, default='results',
                        help='Directory to save results')
    parser.add_argument('--num-epochs', type=int, default=3,
                        help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=16,
                        help='Training batch size')
    parser.add_argument('--learning-rate', type=float, default=2e-5,
                        help='Learning rate')
    parser.add_argument('--max-length', type=int, default=512,
                        help='Maximum sequence length')
    parser.add_argument('--fast-mode', action='store_true',
                        help='Run in fast mode (small subset)')
    
    args = parser.parse_args()
    
    train_model(
        train_file=args.train_file,
        test_file=args.test_file,
        model_name=args.model_name,
        output_dir=args.output_dir,
        results_dir=args.results_dir,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        max_length=args.max_length,
        fast_mode=args.fast_mode
    )
