"""
Streamlit UI for Sentiment Analysis
Provides a simple web interface to interact with the API
"""
import os
import streamlit as st
import requests
from typing import Optional


# Configuration
API_URL = os.getenv('API_URL', 'http://api:8000')


def predict_sentiment(text: str) -> Optional[dict]:
    """
    Call the API to predict sentiment
    
    Args:
        text (str): Text to analyze
        
    Returns:
        dict: Response with sentiment and confidence, or None if error
    """
    try:
        response = requests.post(
            f"{API_URL}/predict",
            json={"text": text},
            timeout=10
        )
        response.raise_for_status()
        return response.json()
    except requests.exceptions.ConnectionError:
        st.error("❌ Cannot connect to API. Make sure the API service is running.")
        return None
    except requests.exceptions.Timeout:
        st.error("❌ API request timed out. Please try again.")
        return None
    except requests.exceptions.HTTPError as e:
        st.error(f"❌ API error: {e.response.json().get('detail', 'Unknown error')}")
        return None
    except Exception as e:
        st.error(f"❌ Unexpected error: {str(e)}")
        return None


def check_api_health() -> bool:
    """
    Check if API is healthy
    
    Returns:
        bool: True if API is healthy, False otherwise
    """
    try:
        response = requests.get(f"{API_URL}/health", timeout=5)
        return response.status_code == 200
    except:
        return False


def main():
    """Main Streamlit application"""
    
    # Page configuration
    st.set_page_config(
        page_title="Sentiment Analysis",
        page_icon="🎭",
        layout="centered"
    )
    
    # Title and description
    st.title("🎭 Sentiment Analysis")
    st.markdown("""
    Analyze the sentiment of any text using our BERT-based model.
    Enter your text below and get instant sentiment predictions!
    """)
    
    # API health check
    with st.sidebar:
        st.header("System Status")
        if check_api_health():
            st.success("✅ API is healthy")
        else:
            st.error("❌ API is not responding")
        
        st.markdown("---")
        st.markdown("""
        ### About
        This app uses a fine-tuned DistilBERT model 
        trained on IMDB movie reviews to classify 
        text as positive or negative.
        
        ### How to use
        1. Enter your text in the box
        2. Click 'Analyze Sentiment'
        3. See the results!
        """)
    
    # Main content area
    st.markdown("---")
    
    # Text input
    text_input = st.text_area(
        "Enter text to analyze:",
        height=150,
        placeholder="Type or paste your text here...",
        help="Enter any text you want to analyze for sentiment"
    )
    
    # Example texts
    st.markdown("**Quick examples:**")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("😊 Positive example"):
            text_input = "I absolutely loved this movie! The acting was superb and the plot kept me engaged throughout."
            st.experimental_rerun()
    
    with col2:
        if st.button("😞 Negative example"):
            text_input = "This was a terrible experience. I'm very disappointed and frustrated with the service."
            st.experimental_rerun()
    
    with col3:
        if st.button("🤔 Mixed example"):
            text_input = "The product has some good features, but overall I'm not sure if it's worth the price."
            st.experimental_rerun()
    
    st.markdown("---")
    
    # Analyze button
    if st.button("🔍 Analyze Sentiment", type="primary", use_container_width=True):
        if not text_input or not text_input.strip():
            st.warning("⚠️ Please enter some text to analyze.")
        else:
            with st.spinner("Analyzing sentiment..."):
                result = predict_sentiment(text_input.strip())
                
                if result:
                    st.markdown("### Results")
                    
                    # Display sentiment with color
                    sentiment = result['sentiment']
                    confidence = result['confidence']
                    
                    # Create columns for better layout
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        if sentiment == 'positive':
                            st.success(f"### 😊 {sentiment.upper()}")
                        else:
                            st.error(f"### 😞 {sentiment.upper()}")
                    
                    with col2:
                        st.metric("Confidence", f"{confidence:.2%}")
                    
                    # Confidence bar
                    st.progress(confidence)
                    
                    # Interpretation
                    st.markdown("---")
                    st.markdown("**Interpretation:**")
                    
                    if confidence > 0.9:
                        st.info("🎯 Very confident prediction")
                    elif confidence > 0.7:
                        st.info("✅ Confident prediction")
                    elif confidence > 0.5:
                        st.info("⚠️ Moderate confidence")
                    else:
                        st.warning("⚠️ Low confidence - the sentiment is ambiguous")
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: gray; font-size: 0.8em;'>
        Powered by DistilBERT | Built with Streamlit & FastAPI
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
