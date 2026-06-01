# Cyber-Bullying Prediction

A machine learning project that automatically detects cyberbullying in social media text using NLP and classical ML classifiers. Built on the Formspring Q&A dataset, it applies TF-IDF text vectorization and trains six classifiers with GridSearchCV hyperparameter tuning to identify harmful content.

The dataset is included in this repository (`Formspring.csv`).

---

## 🧠 Problem Statement

Cyberbullying on social platforms causes significant psychological harm, especially among teenagers. Manual moderation at scale is impossible. This project builds an automated binary classifier — **bullying vs. non-bullying** — to flag harmful Q&A posts for review, enabling faster content moderation.

---

## 📂 Project Structure

```
Cyber-Bullying Prediction/
├── cyber_bullying.ipynb    # Full analysis and model training pipeline
├── Formspring.csv          # Dataset: 13,147 labeled Q&A entries
├── requirements.txt        # Python dependencies
└── README.md
```

---

## 📊 Dataset

| Property | Detail |
|----------|--------|
| Source | Formspring — anonymous Q&A social platform |
| Size | 13,147 entries |
| Label | Binary: cyberbullying / non-cyberbullying |
| Challenge | Heavily imbalanced — majority class is non-bullying |

Formspring was a platform notorious for anonymous harassment, making it a real-world testbed for cyberbullying detection research.

---

## ⚙️ Methodology

### 1. Text Preprocessing
- Lowercasing and punctuation removal
- Stopword removal using NLTK English corpus
- Stemming via `SnowballStemmer` (English)

### 2. Feature Engineering
- **TF-IDF Vectorization** — captures term importance relative to the corpus, outperforming raw counts for short social media text

### 3. Model Training & Tuning
Six classifiers trained with **GridSearchCV** (5-fold cross-validation):

| Model | Key Hyperparameters Tuned |
|-------|--------------------------|
| Support Vector Classifier (SVC) | kernel, C, gamma |
| Multinomial Naive Bayes | alpha |
| Decision Tree | max_depth, criterion |
| Logistic Regression | C, solver |
| Ridge Classifier | alpha |
| SGD Classifier | loss, alpha, penalty |

---

## 📈 Results

| Model | Accuracy | Precision | Recall |
|-------|----------|-----------|--------|
| **SVC (sigmoid kernel)** | **95.08%** | **80.52%** | 25.73% |
| Multinomial Naive Bayes | 94.02% | 53.62% | 15.35% |
| Decision Tree | 93.11% | 41.88% | 33.20% |

> **Note on class imbalance:** High accuracy figures are partially inflated by the majority non-bullying class. The low recall scores (especially for SVC and NB) indicate models are conservative — they miss many true bullying instances. In a real moderation system, **recall** matters more: a false negative (missed bullying) is more harmful than a false positive. Future work should address this via SMOTE oversampling, class-weight adjustment, or ensemble methods.

---

## 🛠️ Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/aminuambursa/Cyber-Bullying-Prediction.git
   cd Cyber-Bullying-Prediction
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Download NLTK data**
   ```python
   import nltk
   nltk.download('stopwords')
   ```

4. **Run the notebook**
   ```bash
   jupyter notebook cyber_bullying.ipynb
   ```

---

## 📦 Dependencies

```
jupyter
pandas
numpy
matplotlib
scikit-learn
nltk
```

---

## 🔍 Key Findings

- **SVC with sigmoid kernel** achieves the highest precision (80.52%) — fewest false positives, good for low-noise flagging pipelines
- **Decision Tree** achieves the best recall (33.20%) — catches more actual bullying cases at the cost of more false alarms
- **Class imbalance** is the core challenge: ~94% baseline accuracy is achievable by predicting "non-bullying" for every sample
- TF-IDF effectively captures lexical signals of harassment (slurs, aggressive phrasing) even in short text snippets

---

## 🚀 Future Work

- Address class imbalance with **SMOTE** or **class_weight='balanced'**
- Experiment with **transformer-based models** (BERT, RoBERTa) for contextual understanding
- Add **F1-score** and **ROC-AUC** as primary evaluation metrics
- Deploy as a REST API for real-time moderation integration

---

## 📄 License

Open for academic and portfolio use. Please cite appropriately if using this work.

---

## 👤 Author

**Aminu Musa Ambursa**

[![GitHub](https://img.shields.io/badge/GitHub-aminuambursa-black?logo=github)](https://github.com/aminuambursa)
