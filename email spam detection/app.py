import os
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import json
import string
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud

# Set page config
st.set_page_config(
    page_title="SentriSpam - Email Spam Detection Hub",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern, premium dark UI (Slate theme with neon cyan/coral accents)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&family=JetBrains+Mono&display=swap');
    
    /* Overall page styling */
    .stApp {
        background-color: #0F172A;
        color: #F8FAFC;
        font-family: 'Outfit', sans-serif;
    }
    
    /* Header / Titles */
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Outfit', sans-serif;
        font-weight: 700;
        letter-spacing: -0.025em;
    }
    
    .main-title {
        background: linear-gradient(135deg, #38BDF8, #818CF8, #C084FC);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3rem;
        font-weight: 800;
        margin-bottom: 0.5rem;
    }
    
    .subtitle {
        color: #94A3B8;
        font-size: 1.15rem;
        margin-bottom: 2rem;
    }
    
    /* Card Container */
    .card {
        background: rgba(30, 41, 59, 0.7);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        padding: 24px;
        margin-bottom: 24px;
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.3), 0 4px 6px -4px rgba(0, 0, 0, 0.3);
    }
    
    /* Predictions Indicator */
    .indicator-ham {
        background: rgba(16, 185, 129, 0.15);
        border: 1px solid rgba(16, 185, 129, 0.3);
        color: #34D399;
        padding: 16px;
        border-radius: 12px;
        font-size: 1.5rem;
        font-weight: 700;
        text-align: center;
        margin-top: 15px;
    }
    
    .indicator-spam {
        background: rgba(244, 63, 94, 0.15);
        border: 1px solid rgba(244, 63, 94, 0.3);
        color: #FB7185;
        padding: 16px;
        border-radius: 12px;
        font-size: 1.5rem;
        font-weight: 700;
        text-align: center;
        margin-top: 15px;
    }
    
    /* Custom table */
    .styled-table {
        width: 100%;
        border-collapse: collapse;
        margin: 15px 0;
        font-size: 0.95rem;
        border-radius: 8px;
        overflow: hidden;
    }
    .styled-table th {
        background-color: #1E293B;
        color: #38BDF8;
        text-align: left;
        padding: 12px 15px;
        font-weight: 600;
    }
    .styled-table td {
        padding: 12px 15px;
        border-bottom: 1px solid rgba(255, 255, 255, 0.05);
    }
    .styled-table tr:hover {
        background-color: rgba(255, 255, 255, 0.02);
    }
    
    /* Code formatting */
    code, pre {
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 0.88rem !important;
    }
</style>
""", unsafe_allow_html=True)

# Helper function to get preprocessing steps details
def get_preprocessing_steps(text: str):
    from nltk.tokenize import word_tokenize
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    
    steps = []
    steps.append(("Input Text", text))
    
    # 1. Lowercasing
    lowercased = text.lower()
    steps.append(("1. Lowercasing", lowercased))
    
    # 2. Punctuation removal
    no_punct = lowercased.translate(str.maketrans('', '', string.punctuation))
    steps.append(("2. Punctuation Removal", no_punct))
    
    # 3. Tokenization
    try:
        tokens = word_tokenize(no_punct)
    except Exception:
        # Fallback if tokenizer isn't loaded
        tokens = no_punct.split()
    steps.append(("3. Tokenization", str(tokens)))
    
    # 4. Stopword removal
    try:
        stop_words = set(stopwords.words('english'))
        filtered = [word for word in tokens if word not in stop_words]
    except Exception:
        filtered = tokens
    steps.append(("4. Stopword Removal", str(filtered)))
    
    # 5. Lemmatization
    try:
        lemmatizer = WordNetLemmatizer()
        lemmatized = [lemmatizer.lemmatize(word) for word in filtered]
    except Exception:
        lemmatized = filtered
    steps.append(("5. Lemmatization", str(lemmatized)))
    
    # Final preprocessed text
    final_text = " ".join(lemmatized)
    steps.append(("6. Final Preprocessed Text", final_text))
    
    return steps, final_text

# Cached loading of models and assets
@st.cache_resource
def load_models():
    models_dir = "models"
    vectorizer_path = os.path.join(models_dir, "tfidf_vectorizer.pkl")
    nb_path = os.path.join(models_dir, "naive_bayes_model.pkl")
    svm_path = os.path.join(models_dir, "svm_model.pkl")
    metrics_path = os.path.join(models_dir, "metrics.json")
    
    # Check if files exist
    if not (os.path.exists(vectorizer_path) and os.path.exists(nb_path) and os.path.exists(svm_path)):
        return None, None, None, None
        
    try:
        with open(vectorizer_path, 'rb') as f:
            vectorizer = pickle.load(f)
        with open(nb_path, 'rb') as f:
            nb_model = pickle.load(f)
        with open(svm_path, 'rb') as f:
            svm_model = pickle.load(f)
        with open(metrics_path, 'r') as f:
            metrics = json.load(f)
        return vectorizer, nb_model, svm_model, metrics
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None, None, None, None

# Load dataset for Word Cloud & Insights
@st.cache_data
def load_dataset_corpus():
    dataset_path = os.path.join("dataset", "spam.csv")
    if not os.path.exists(dataset_path):
        return None, None
    try:
        df = pd.read_csv(dataset_path, encoding='latin-1')
        df = df.iloc[:, [0, 1]]
        df.columns = ['label', 'text']
        df = df.dropna()
        df['label'] = df['label'].str.lower().str.strip()
        
        spam_corpus = " ".join(df[df['label'] == 'spam']['text'].astype(str))
        ham_corpus = " ".join(df[df['label'] == 'ham']['text'].astype(str))
        return spam_corpus, ham_corpus
    except Exception as e:
        st.warning(f"Could not load dataset for word clouds: {e}")
        return None, None

# Load resources
vectorizer, nb_model, svm_model, metrics = load_models()
spam_corpus, ham_corpus = load_dataset_corpus()

# App Header
st.markdown("<div class='main-title'>SentriSpam Hub</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Production-Grade Email & SMS Spam Analysis Dashboard utilizing Machine Learning</div>", unsafe_allow_html=True)

# Warning if models are missing
if vectorizer is None:
    st.error("⚠️ Pickled models or vectorizers not found! Please run the training script to generate them:")
    st.code("python train_model.py")
    st.stop()

# Sidebar for controls
with st.sidebar:
    st.image("https://img.icons8.com/nolan/256/shield.png", width=100)
    st.markdown("### Model Selection")
    selected_model_name = st.selectbox(
        "Choose Classification Model:",
        options=["Support Vector Machine (SVM)", "Multinomial Naive Bayes"],
        index=0
    )
    
    st.markdown("---")
    st.markdown("### Info")
    st.markdown("""
    *SentriSpam* uses NLP to clean and lemmatize text, extract TF-IDF features (unigrams and bigrams), and run prediction models to determine whether messages are spam or safe.
    """)
    st.markdown("Developed with ❤️ using Streamlit & Scikit-Learn.")

# Map model choice
model = svm_model if selected_model_name.startswith("Support Vector") else nb_model
model_key = "svm" if selected_model_name.startswith("Support Vector") else "naive_bayes"

# Tabs
tab1, tab2, tab3 = st.tabs(["💬 Single Predictor", "📁 Bulk Upload Classifier", "📊 Insights & Dashboard"])

# --- TAB 1: Single Message Predictor ---
with tab1:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("Classify a Single Message")
    st.write("Enter an email or SMS text below to test the spam classifier in real-time.")
    
    # Input Area
    user_input = st.text_area(
        "Message Text:",
        value="CONGRATULATIONS! You have been selected to receive a free $1000 gift card! Reply immediately to claim your reward.",
        height=150
    )
    
    if st.button("Analyze Message", type="primary"):
        if user_input.strip() == "":
            st.warning("Please enter some text to classify.")
        else:
            # Preprocess the text
            steps, cleaned_text = get_preprocessing_steps(user_input)
            
            # Vectorize
            vectorized_input = vectorizer.transform([cleaned_text])
            
            # Predict
            prediction = model.predict(vectorized_input)[0]
            
            # Confidence
            proba = model.predict_proba(vectorized_input)[0]
            classes = model.classes_.tolist()
            ham_idx = classes.index('ham')
            spam_idx = classes.index('spam')
            
            ham_prob = proba[ham_idx]
            spam_prob = proba[spam_idx]
            
            # Outputs
            col1, col2 = st.columns([1, 1])
            
            with col1:
                st.markdown("### Prediction Results")
                if prediction == 'spam':
                    st.markdown(f"<div class='indicator-spam'>🚨 SPAM detected!</div>", unsafe_allow_html=True)
                    st.metric(label="Spam Probability", value=f"{spam_prob * 100:.2f}%")
                    st.progress(float(spam_prob))
                else:
                    st.markdown(f"<div class='indicator-ham'>✅ HAM (Safe Message)</div>", unsafe_allow_html=True)
                    st.metric(label="Ham Probability", value=f"{ham_prob * 100:.2f}%")
                    st.progress(float(ham_prob))
                    
            with col2:
                st.markdown("### Text Preprocessing Steps")
                st.write("See how the message text is processed before being vectorized:")
                
                # HTML Table
                table_html = "<table class='styled-table'><thead><tr><th>Step</th><th>Resulting Text / Tokens</th></tr></thead><tbody>"
                for step_name, step_val in steps:
                    table_html += f"<tr><td><strong>{step_name}</strong></td><td><code>{step_val}</code></td></tr>"
                table_html += "</tbody></table>"
                st.markdown(table_html, unsafe_allow_html=True)
                
    st.markdown("</div>", unsafe_allow_html=True)

# --- TAB 2: Bulk CSV Upload ---
with tab2:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("Bulk File Classification")
    st.write("Upload a CSV file of email/SMS messages to perform batch predictions.")
    
    uploaded_file = st.file_uploader("Upload CSV file:", type=["csv"])
    
    if uploaded_file is not None:
        try:
            # Read CSV
            df_bulk = pd.read_csv(uploaded_file, encoding='latin-1')
            st.success("File uploaded successfully!")
            
            # Select column
            columns = df_bulk.columns.tolist()
            text_column = st.selectbox(
                "Select the column containing the text to analyze:",
                options=columns,
                index=0
            )
            
            if st.button("Run Bulk Predictions"):
                with st.spinner("Processing text and running classifier..."):
                    # Preprocess and predict
                    from utils.preprocessing import preprocess_text
                    
                    # Apply preprocessing
                    df_bulk['clean_text'] = df_bulk[text_column].astype(str).apply(preprocess_text)
                    
                    # Transform
                    vecs = vectorizer.transform(df_bulk['clean_text'])
                    
                    # Predict
                    df_bulk['predicted_label'] = model.predict(vecs)
                    
                    # Get Probabilities
                    probs = model.predict_proba(vecs)
                    classes = model.classes_.tolist()
                    spam_idx = classes.index('spam')
                    df_bulk['spam_probability'] = probs[:, spam_idx]
                    
                    # Drop cleaning column from display
                    df_display = df_bulk.drop(columns=['clean_text'])
                    
                    # Metrics
                    total_count = len(df_bulk)
                    spam_count = int(df_bulk['predicted_label'].value_counts().get('spam', 0))
                    ham_count = int(df_bulk['predicted_label'].value_counts().get('ham', 0))
                    spam_pct = (spam_count / total_count) * 100 if total_count > 0 else 0
                    
                    # Dashboard Metrics
                    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
                    col_m1.metric("Total Messages", total_count)
                    col_m2.metric("Spam Messages", spam_count)
                    col_m3.metric("Ham Messages", ham_count)
                    col_m4.metric("Spam Ratio", f"{spam_pct:.1f}%")
                    
                    # Layout graphs and table
                    col_g1, col_g2 = st.columns([1, 2])
                    
                    with col_g1:
                        # Pie chart
                        fig, ax = plt.subplots(figsize=(4, 4))
                        fig.patch.set_facecolor('#1E293B')
                        ax.set_facecolor('#1E293B')
                        colors = ['#06B6D4', '#F43F5E']
                        ax.pie(
                            [ham_count, spam_count], 
                            labels=['Ham', 'Spam'], 
                            autopct='%1.1f%%', 
                            colors=colors,
                            textprops={'color': '#F8FAFC', 'weight': 'bold', 'size': 12},
                            startangle=90
                        )
                        ax.axis('equal')
                        st.pyplot(fig)
                        
                    with col_g2:
                        st.markdown("#### Sample Predictions")
                        st.dataframe(df_display.head(50), height=300)
                        
                        # Export predictions
                        csv_data = df_display.to_csv(index=False).encode('utf-8')
                        st.download_button(
                            label="📥 Download Predictions CSV",
                            data=csv_data,
                            file_name="sentrispam_predictions.csv",
                            mime="text/csv"
                        )
        except Exception as e:
            st.error(f"Error parsing file: {e}")
            
    st.markdown("</div>", unsafe_allow_html=True)

# --- TAB 3: Model Performance & Insights ---
with tab3:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("Model Performance Dashboard & Dataset Insights")
    
    # 1. Performance comparison
    st.markdown("### Classifiers Comparison")
    
    col_met1, col_met2 = st.columns(2)
    
    for key, name in [("naive_bayes", "Multinomial Naive Bayes"), ("svm", "Support Vector Machine (SVM)")]:
        m = metrics[key]
        with col_met1 if key == "naive_bayes" else col_met2:
            st.markdown(f"#### {name}")
            col_s1, col_s2, col_s3, col_s4 = st.columns(4)
            col_s1.metric("Accuracy", f"{m['accuracy']*100:.2f}%")
            col_s2.metric("Precision", f"{m['precision']*100:.2f}%")
            col_s3.metric("Recall", f"{m['recall']*100:.2f}%")
            col_s4.metric("F1-Score", f"{m['f1_score']*100:.2f}%")
            
            # Plot Confusion Matrix
            cm = np.array(m['confusion_matrix'])
            fig_cm, ax_cm = plt.subplots(figsize=(4, 3))
            fig_cm.patch.set_facecolor('#1E293B')
            ax_cm.set_facecolor('#1E293B')
            
            # Custom confusion matrix plot to avoid seaborn dependecy issues
            sns.heatmap(
                cm, annot=True, fmt='d', cmap='Blues' if key == "naive_bayes" else 'Purples',
                xticklabels=['Ham', 'Spam'], yticklabels=['Ham', 'Spam'],
                ax=ax_cm, cbar=False, annot_kws={"size": 12, "weight": "bold"}
            )
            ax_cm.set_title(f"{name} Confusion Matrix", color='#F8FAFC', fontsize=10, pad=10)
            ax_cm.set_xlabel('Predicted Label', color='#F8FAFC', fontsize=8)
            ax_cm.set_ylabel('True Label', color='#F8FAFC', fontsize=8)
            ax_cm.tick_params(colors='#F8FAFC', labelsize=8)
            for text in ax_cm.texts:
                text.set_color('#F8FAFC')
            plt.tight_layout()
            st.pyplot(fig_cm)
            
    st.markdown("---")
    
    # 2. Word Clouds
    if spam_corpus and ham_corpus:
        st.markdown("### Vocabulary Insights (Word Clouds)")
        st.write("Visual representation of words occurring most frequently in Spam vs. Ham messages in the training dataset:")
        
        col_wc1, col_wc2 = st.columns(2)
        
        with col_wc1:
            st.markdown("<h4 style='color:#FB7185; text-align:center;'>Spam Word Cloud</h4>", unsafe_allow_html=True)
            # Create word cloud
            try:
                wc_spam = WordCloud(
                    width=600, height=350, background_color='#1E293B',
                    colormap='Reds', max_words=80
                ).generate(spam_corpus)
                fig_wc1, ax_wc1 = plt.subplots(figsize=(6, 3.5))
                fig_wc1.patch.set_facecolor('#1E293B')
                ax_wc1.imshow(wc_spam, interpolation='bilinear')
                ax_wc1.axis('off')
                plt.tight_layout()
                st.pyplot(fig_wc1)
            except Exception as e:
                st.error(f"Error plotting spam word cloud: {e}")
                
        with col_wc2:
            st.markdown("<h4 style='color:#34D399; text-align:center;'>Ham Word Cloud</h4>", unsafe_allow_html=True)
            try:
                wc_ham = WordCloud(
                    width=600, height=350, background_color='#1E293B',
                    colormap='Greens', max_words=80
                ).generate(ham_corpus)
                fig_wc2, ax_wc2 = plt.subplots(figsize=(6, 3.5))
                fig_wc2.patch.set_facecolor('#1E293B')
                ax_wc2.imshow(wc_ham, interpolation='bilinear')
                ax_wc2.axis('off')
                plt.tight_layout()
                st.pyplot(fig_wc2)
            except Exception as e:
                st.error(f"Error plotting ham word cloud: {e}")
    else:
        st.info("💡 Place the raw dataset at `dataset/spam.csv` to generate vocabulary Word Clouds.")
        
    st.markdown("</div>", unsafe_allow_html=True)
