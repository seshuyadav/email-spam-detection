# SentriSpam - Email Spam Detection Hub 🛡️

SentriSpam is a production-grade machine learning system designed to perform high-fidelity Email and SMS spam detection. It includes a complete Natural Language Processing (NLP) text preprocessing pipeline, feature extraction using TF-IDF, model training and evaluation using Multinomial Naive Bayes and Support Vector Machine (SVM) models, and a modern web interface built in Streamlit.

---

## 🚀 Key Features

* **Real-time Prediction**: Classify any input message as `Ham` (Safe) or `Spam` with dynamic probability confidence scores.
* **NLP Pipeline Visualizer**: Step-by-step visibility into the preprocessing pipeline (lowercasing, punctuation removal, tokenization, stopword removal, and WordNet lemmatization).
* **Bulk File Classification**: Upload a CSV of messages, map column headers, and perform fast batch prediction with visual dashboard metrics and down-loadable results.
* **Insights & Diagnostics**: Compare model statistics (Accuracy, Precision, Recall, F1-Score), explore side-by-side Confusion Matrices, and visualize vocabulary highlights using Ham and Spam Word Clouds.

---

## 🛠️ Tech Stack & Directory Structure

* **Language**: Python 3.11
* **Framework**: Streamlit
* **Libraries**: Scikit-Learn, Pandas, NumPy, NLTK, Matplotlib, Seaborn, WordCloud

```
email spam detection/
│
├── .conda/                   # Local Python Virtual Environment
├── dataset/                  # Contains downloaded spam.csv dataset
├── models/                   # Pickled models, vectorizers, and metrics.json
│   ├── naive_bayes_model.pkl
│   ├── svm_model.pkl
│   ├── tfidf_vectorizer.pkl
│   └── metrics.json
│
├── utils/
│   ├── __init__.py
│   └── preprocessing.py      # Core NLP Preprocessing Pipeline
│
├── requirements.txt          # Python Dependency List
├── train_model.py            # Automated Model Training Pipeline
└── app.py                    # Streamlit Web Application Interface
```

---

## ⚙️ Setup & Installation

### 1. Prerequisites
Ensure that Python 3.11 and the conda environment are configured. 

### 2. Install Dependencies
Run the package installation using the environment Python:
```bash
.conda/python.exe -m pip install -r requirements.txt
```

---

## 📊 Training the Models

If you ever wish to re-train the classifiers or update the vocabulary features, simply execute the training pipeline script:
```bash
.conda/python.exe train_model.py
```
This will automatically:
1. Download the SMS Spam Collection dataset (if not present).
2. Clean and preprocess the corpus.
3. Fit and save the `TfidfVectorizer`.
4. Train and serialize both the Multinomial Naive Bayes and SVM classifiers.
5. Save evaluation metrics metadata to `models/metrics.json`.

---

## 🖥️ Running the Streamlit App

Start the SentriSpam web interface using:
```bash
.conda/Scripts/streamlit.exe run app.py
```
After launching, the app will automatically open in your web browser (usually at `http://localhost:8501`).

---

## 📈 Model Performance Benchmark

Evaluation metrics evaluated on a 20% stratified test set (1,114 messages):

| Classifier | Accuracy | Precision (Spam) | Recall (Spam) | F1-Score |
| :--- | :--- | :--- | :--- | :--- |
| **Multinomial Naive Bayes** | 97.40% | **100.00%** | 80.54% | 89.22% |
| **Support Vector Machine (SVM)** | **98.56%** | 99.26% | **89.93%** | **94.37%** |

*Note: For email spam detection, Naive Bayes has the advantage of a 100% precision score (0% false positives, meaning no safe emails are incorrectly blocked), whereas the SVM provides better overall accuracy and recall.*
