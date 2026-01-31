"""
Download a pre-trained Hugging Face model into model_output/ for demo purposes.
Usage:
    python scripts/download_model.py --model-name distilbert-base-uncased

This is optional. For real training, run `scripts/train.py` to produce model artifacts.
"""
import argparse
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSequenceClassification


def download_model(model_name: str = 'distilbert-base-uncased', output_dir: str = 'model_output'):
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    print(f"Downloading tokenizer and model: {model_name} -> {output_dir}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    tokenizer.save_pretrained(output_dir)
    model.save_pretrained(output_dir)
    print("Download complete.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Download HF model into model_output/')
    parser.add_argument('--model-name', type=str, default='distilbert-base-uncased')
    parser.add_argument('--output-dir', type=str, default='model_output')
    args = parser.parse_args()
    download_model(args.model_name, args.output_dir)
