# Sentiment Analysis MLOps Pipeline

A complete production-ready sentiment analysis system using BERT/DistilBERT, featuring data preprocessing, model fine-tuning, REST API deployment, and a web interface.

## 🎯 Project Overview

This project implements a full MLOps pipeline for sentiment analysis:
- **Data Preprocessing**: Clean and prepare IMDB dataset
- **Model Training**: Fine-tune DistilBERT for binary sentiment classification
- **REST API**: FastAPI service for predictions
- **Web Interface**: Streamlit UI for easy interaction
- **Containerization**: Docker & Docker Compose for deployment
- **Batch Processing**: Script for processing multiple texts

## 🏗️ Architecture

```
┌─────────────┐      ┌──────────────┐      ┌─────────────┐
│   Streamlit │─────>│   FastAPI    │─────>│   BERT      │
│      UI     │      │     API      │      │   Model     │
└─────────────┘      └──────────────┘      └─────────────┘
     :8501                :8000              model_output/
```

## 📁 Project Structure

```
sentiment-analysis-project/
├── data/
│   ├── raw/                 # Raw dataset (gitignored)
│   └── processed/           # Cleaned train/test CSV files
├── model_output/            # Fine-tuned model artifacts (gitignored)
├── results/                 # Metrics and predictions (gitignored)
├── scripts/
│   ├── preprocess.py        # Data preprocessing
│   ├── train.py             # Model training
│   └── batch_predict.py     # Batch predictions
├── src/
│   ├── api.py               # FastAPI application
│   └── ui.py                # Streamlit application
├── tests/                   # Unit tests (optional)
├── Dockerfile.api           # API container
├── Dockerfile.ui            # UI container
├── docker-compose.yml       # Orchestration
├── requirements.txt         # Python dependencies
├── .env.example             # Environment variables template
├── .gitignore
└── README.md
```

## 🚀 Quick Start

### Prerequisites

- Docker & Docker Compose
- Python 3.10+ (for local development)
- 8GB+ RAM recommended
- GPU optional (for faster training)

### Step 1: Clone and Setup

```bash
git clone <repository-url>
cd sentiment-analysis-project
cp .env.example .env
```

### Step 2: Prepare Data

Run the preprocessing script to download and clean the IMDB dataset:

```bash
# Install dependencies (if running locally)
pip install -r requirements.txt

# Preprocess data (this will download ~80MB dataset)
python scripts/preprocess.py --output-dir data/processed

# For quick testing with fewer samples:
python scripts/preprocess.py --max-samples 1000
```

This creates:
- `data/processed/train.csv` (25,000 samples)
- `data/processed/test.csv` (25,000 samples)

### Step 3: Train the Model

```bash
# Train with default settings (3 epochs, DistilBERT)
python scripts/train.py

# Custom training
python scripts/train.py \
    --model-name distilbert-base-uncased \
    --num-epochs 3 \
    --batch-size 16 \
    --learning-rate 2e-5
```

**Training time**: ~30-60 minutes on GPU, 2-4 hours on CPU

This generates:
- `model_output/` - Model weights, config, tokenizer
- `results/metrics.json` - Evaluation metrics
- `results/run_summary.json` - Hyperparameters and results

### Step 4: Deploy with Docker

```bash
# Build and start all services
docker-compose up --build -d

# Check container health
docker ps

# View logs
docker-compose logs -f
```

Services will be available at:
- **API**: http://localhost:8000
- **API Docs**: http://localhost:8000/docs
- **UI**: http://localhost:8501

### Step 5: Use the Application

#### Web Interface
1. Open http://localhost:8501
2. Enter text in the input box
3. Click "Analyze Sentiment"
4. View results with confidence scores

#### API Usage

```bash
# Health check
curl http://localhost:8000/health

# Predict sentiment
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "This movie was fantastic!"}'

# Response
{
  "sentiment": "positive",
  "confidence": 0.9876
}
```

#### Python Example

```python
import requests

response = requests.post(
    "http://localhost:8000/predict",
    json={"text": "I really enjoyed this product!"}
)
print(response.json())
# {'sentiment': 'positive', 'confidence': 0.9543}
```

## 📊 Batch Predictions

Process multiple texts from a CSV file:

```bash
# Create input CSV with 'text' column
# Example: data/unseen/predict_data.csv

# Run batch predictions
python scripts/batch_predict.py \
    --input-file data/unseen/predict_data.csv \
    --output-file results/predictions.csv \
    --model-path model_output

# Or inside Docker
docker-compose exec api python scripts/batch_predict.py \
    --input-file /app/data/unseen/input.csv \
    --output-file /app/results/output.csv
```

Output CSV will include:
- All original columns
- `predicted_sentiment` (positive/negative)
- `confidence` (0.0 to 1.0)

## 🧪 API Endpoints

### GET /health
Health check endpoint

**Response**: `{"status": "ok"}`

### POST /predict
Predict sentiment for text

**Request**:
```json
{
  "text": "Your text here"
}
```

**Response**:
```json
{
  "sentiment": "positive|negative",
  "confidence": 0.95
}
```

**Error Responses**:
- 400: Invalid input (empty text, too long)
- 500: Prediction error
- 503: Model not loaded

## 🔧 Configuration

### Environment Variables

See `.env.example` for all configuration options:

```bash
# API settings
API_PORT=8000

# UI settings
UI_PORT=8501

# Model settings
MODEL_PATH=/app/model_output
MODEL_NAME=distilbert-base-uncased

# Training settings
BATCH_SIZE=16
LEARNING_RATE=2e-5
NUM_EPOCHS=3
```

### Model Selection

The project uses **DistilBERT** by default for faster inference:
- 40% smaller than BERT-base
- 60% faster
- 97% of BERT's performance

Alternative models (change in `.env` or command line):
- `bert-base-uncased` - Original BERT (slower, slightly better)
- `roberta-base` - RoBERTa variant
- `albert-base-v2` - Lighter alternative

## 📈 Performance Metrics

Expected performance on IMDB test set:

| Metric | Score |
|--------|-------|
| Accuracy | ~0.91-0.93 |
| Precision | ~0.90-0.92 |
| Recall | ~0.91-0.93 |
| F1 Score | ~0.91-0.93 |

View detailed metrics in `results/metrics.json` after training.

## 🛠️ Development

### Local Development

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run API locally
python src/api.py

# Run UI locally (in another terminal)
streamlit run src/ui.py
```

### Running Tests

```bash
# Run unit tests (if implemented)
pytest tests/

# Test API endpoints
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "test"}'
```

## 🐳 Docker Commands

```bash
# Build containers
docker-compose build

# Start services
docker-compose up -d

# View logs
docker-compose logs -f api
docker-compose logs -f ui

# Stop services
docker-compose down

# Restart specific service
docker-compose restart api

# Access container shell
docker-compose exec api bash
```

## 📝 Data Format

### Input CSV (for batch processing)
```csv
text
"This movie was amazing!"
"Terrible experience, very disappointed."
```

### Output CSV
```csv
text,predicted_sentiment,confidence
"This movie was amazing!",positive,0.9876
"Terrible experience, very disappointed.",negative,0.9543
```

### Training Data Format
```csv
text,label
"Great movie, highly recommend!",1
"Worst film I've ever seen.",0
```

## 🔍 Troubleshooting

### Issue: Model files not found
**Solution**: Ensure you've run `python scripts/train.py` before building Docker images

### Issue: Out of memory during training
**Solution**: Reduce batch size: `python scripts/train.py --batch-size 8`

### Issue: API container unhealthy
**Solution**: Check if model_output/ exists and contains required files

### Issue: UI can't connect to API
**Solution**: Ensure both containers are running: `docker ps`

### Issue: Slow predictions
**Solution**: 
- Use GPU if available
- Switch to DistilBERT (default)
- Reduce max_length in API

## 📚 Model Information

### Training Details
- **Base Model**: DistilBERT (distilbert-base-uncased)
- **Dataset**: IMDB Movie Reviews (50k samples)
- **Task**: Binary classification (positive/negative)
- **Optimizer**: AdamW
- **Learning Rate**: 2e-5 with warmup
- **Epochs**: 3 (default)

### Inference
- **Max Sequence Length**: 512 tokens
- **Batch Processing**: Supported
- **Response Time**: ~100-300ms per prediction (CPU)

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is provided as-is for educational purposes.

## 🙏 Acknowledgments

- Hugging Face for Transformers library
- IMDB for the dataset
- FastAPI and Streamlit communities

## 📞 Support

For issues or questions:
1. Check the troubleshooting section
2. Review Docker logs: `docker-compose logs`
3. Open an issue on GitHub

---

**Built with** 🤖 BERT • ⚡ FastAPI • 🎨 Streamlit • 🐳 Docker
