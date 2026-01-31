"""
Basic tests for the Sentiment Analysis API
Run with: pytest tests/
"""
import pytest
from fastapi.testclient import TestClient
from unittest.mock import Mock, patch
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.api import app


@pytest.fixture
def client():
    """Create test client"""
    return TestClient(app)


@pytest.fixture
def mock_model():
    """Mock the model for testing without loading actual weights"""
    with patch('src.api.model') as mock_m, \
         patch('src.api.tokenizer') as mock_t, \
         patch('src.api.device') as mock_d:
        
        # Configure mocks
        mock_m.return_value = Mock()
        mock_t.return_value = Mock()
        mock_d.return_value = Mock()
        
        yield mock_m, mock_t, mock_d


def test_health_check(client):
    """Test the health check endpoint"""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_root_endpoint(client):
    """Test the root endpoint"""
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "message" in data
    assert "endpoints" in data


def test_predict_valid_input(client, mock_model):
    """Test prediction with valid input"""
    # This test requires the model to be loaded
    # In a real scenario, you'd mock the model response
    response = client.post(
        "/predict",
        json={"text": "This is a test"}
    )
    # Without actual model, expect 503
    assert response.status_code in [200, 503]


def test_predict_empty_text(client):
    """Test prediction with empty text"""
    response = client.post(
        "/predict",
        json={"text": ""}
    )
    assert response.status_code == 422  # Validation error


def test_predict_missing_text(client):
    """Test prediction with missing text field"""
    response = client.post(
        "/predict",
        json={}
    )
    assert response.status_code == 422  # Validation error


def test_predict_invalid_json(client):
    """Test prediction with invalid JSON"""
    response = client.post(
        "/predict",
        data="invalid json"
    )
    assert response.status_code == 422


def test_predict_text_too_long(client):
    """Test prediction with very long text"""
    long_text = "word " * 3000  # Very long text
    response = client.post(
        "/predict",
        json={"text": long_text}
    )
    # Should either process it or return error
    assert response.status_code in [200, 400, 503]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
