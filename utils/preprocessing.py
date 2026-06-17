import string
import re
import nltk

def download_nltk_resources():
    """Download required NLTK resources programmatically."""
    resources = ['punkt', 'punkt_tab', 'stopwords', 'wordnet', 'omw-1.4']
    for resource in resources:
        try:
            nltk.download(resource, quiet=True)
        except Exception as e:
            print(f"Warning: Failed to download NLTK resource {resource}: {e}")

# Trigger resource download on import
download_nltk_resources()

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

def preprocess_text(text: str) -> str:
    """
    Preprocesses raw text:
    - Lowercases the text
    - Removes punctuation
    - Tokenizes the text
    - Removes English stopwords
    - Lemmatizes the words
    
    Args:
        text (str): The raw input message.
        
    Returns:
        str: The preprocessed space-separated words.
    """
    if not isinstance(text, str):
        return ""
    
    # 1. Lowercasing
    text = text.lower()
    
    # 2. Punctuation removal
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    # 3. Tokenization
    tokens = word_tokenize(text)
    
    # 4. Stopword removal
    stop_words = set(stopwords.words('english'))
    filtered_tokens = [word for word in tokens if word not in stop_words]
    
    # 5. Lemmatization
    lemmatizer = WordNetLemmatizer()
    lemmatized_tokens = [lemmatizer.lemmatize(word) for word in filtered_tokens]
    
    # Join tokens back
    return " ".join(lemmatized_tokens)
