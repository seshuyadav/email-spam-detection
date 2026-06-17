import os
import urllib.request
import json
import pickle
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

from utils.preprocessing import preprocess_text

# Define paths
DATASET_DIR = "dataset"
DATASET_PATH = os.path.join(DATASET_DIR, "spam.csv")
MODELS_DIR = "models"
DATASET_URL = "https://raw.githubusercontent.com/amankharwal/SMS-Spam-Detection/master/spam.csv"

def ensure_directories():
    """Ensure that dataset and models directories exist."""
    os.makedirs(DATASET_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)

def download_dataset():
    """Download the dataset from the public repository if not already present."""
    if not os.path.exists(DATASET_PATH):
        print(f"Dataset not found locally. Downloading from {DATASET_URL}...")
        try:
            # Add user agent to headers to avoid potential blocks
            req = urllib.request.Request(
                DATASET_URL, 
                headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
            )
            with urllib.request.urlopen(req) as response, open(DATASET_PATH, 'wb') as out_file:
                out_file.write(response.read())
            print(f"Dataset downloaded successfully and saved to {DATASET_PATH}")
        except Exception as e:
            print(f"Error downloading dataset: {e}")
            raise
    else:
        print(f"Dataset found locally at {DATASET_PATH}")

def load_and_clean_data(file_path):
    """Load the dataset and keep only label and text columns."""
    print("Loading and cleaning dataset...")
    # The standard SMS spam dataset usually has latin-1 encoding
    df = pd.read_csv(file_path, encoding='latin-1')
    
    # Select first two columns (v1: label, v2: text)
    df = df.iloc[:, [0, 1]]
    df.columns = ['label', 'text']
    
    # Drop rows with null values
    df = df.dropna()
    
    # Map labels: ham -> ham, spam -> spam
    df['label'] = df['label'].str.lower().str.strip()
    
    # Keep only ham and spam
    df = df[df['label'].isin(['ham', 'spam'])]
    
    print(f"Dataset loaded. Total rows: {len(df)}")
    print(df['label'].value_counts())
    return df

def train_and_evaluate():
    """Main training and evaluation pipeline."""
    ensure_directories()
    download_dataset()
    df = load_and_clean_data(DATASET_PATH)
    
    # Preprocess the text data
    print("Preprocessing text data (lowercasing, punctuation removal, tokenization, stopword removal, lemmatization)...")
    df['clean_text'] = df['text'].apply(preprocess_text)
    
    # Drop any rows where clean_text ended up empty (e.g. messages that only contained punctuation/stopwords)
    df = df[df['clean_text'].str.strip() != '']
    
    # Split into train and test
    X = df['clean_text']
    y = df['label']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Train set size: {len(X_train)}, Test set size: {len(X_test)}")
    
    # TF-IDF Vectorization
    print("Vectorizing text using TF-IDF...")
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    
    # Save vectorizer
    vectorizer_path = os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl")
    with open(vectorizer_path, 'wb') as f:
        pickle.dump(vectorizer, f)
    print(f"Vectorizer saved to {vectorizer_path}")
    
    # 1. Multinomial Naive Bayes
    print("Training Multinomial Naive Bayes model...")
    nb_model = MultinomialNB(alpha=1.0)
    nb_model.fit(X_train_vec, y_train)
    
    # NB predictions
    y_pred_nb = nb_model.predict(X_test_vec)
    
    # 2. SVM Model
    print("Training Support Vector Machine (SVM) model...")
    svm_model = SVC(kernel='linear', C=1.0, probability=True, random_state=42)
    svm_model.fit(X_train_vec, y_train)
    
    # SVM predictions
    y_pred_svm = svm_model.predict(X_test_vec)
    
    # Evaluate models
    metrics = {}
    
    for name, y_pred, model in [("naive_bayes", y_pred_nb, nb_model), ("svm", y_pred_svm, svm_model)]:
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, pos_label='spam')
        rec = recall_score(y_test, y_pred, pos_label='spam')
        f1 = f1_score(y_test, y_pred, pos_label='spam')
        cm = confusion_matrix(y_test, y_pred, labels=['ham', 'spam'])
        
        metrics[name] = {
            "accuracy": float(acc),
            "precision": float(prec),
            "recall": float(rec),
            "f1_score": float(f1),
            # Convert confusion matrix to list for JSON serialization
            # Order: [[TN, FP], [FN, TP]] -> [[ham-pred-ham, ham-pred-spam], [spam-pred-ham, spam-pred-spam]]
            "confusion_matrix": cm.tolist()
        }
        
        print(f"\n--- {name.upper()} Metrics ---")
        print(f"Accuracy:  {acc:.4f}")
        print(f"Precision: {prec:.4f}")
        print(f"Recall:    {rec:.4f}")
        print(f"F1 Score:  {f1:.4f}")
        
        # Save model
        model_path = os.path.join(MODELS_DIR, f"{name}_model.pkl")
        with open(model_path, 'wb') as f:
            pickle.dump(model, f)
        print(f"Model saved to {model_path}")
        
    # Save metrics JSON
    metrics_path = os.path.join(MODELS_DIR, "metrics.json")
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=4)
    print(f"\nMetrics metadata saved to {metrics_path}")

if __name__ == "__main__":
    train_and_evaluate()
