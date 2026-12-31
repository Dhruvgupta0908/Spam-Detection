# 📩 SMS Spam Detection using Machine Learning

An end-to-end NLP application that classifies SMS messages as **Spam** or **Ham (legitimate)** using TF-IDF vectorization and Multinomial Naive Bayes.

[![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)](https://python.org)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-F7931E?logo=scikitlearn)](https://scikit-learn.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-Deployed-FF4B4B?logo=streamlit)](https://streamlit.io)

**[🚀 Live Demo](https://spam-detection-xabwzs9q4uvfdu9jzh3udj.streamlit.app/)**

## Project Overview

Spam messages can contain unwanted promotions, scams, and fraudulent offers. This project uses Natural Language Processing (NLP) and supervised machine learning to automatically identify spam messages.

The application accepts a text message, preprocesses it, converts it into numerical features, and predicts whether it is spam or legitimate.

## Key Features

- Interactive Streamlit web application
- Real-time SMS classification
- NLP-based text preprocessing
- TF-IDF feature extraction
- Comparison of multiple machine learning algorithms
- Accuracy, precision and confusion matrix evaluation
- Serialized model and vectorizer for inference

## Dataset

The training notebook uses an SMS dataset containing two categories:

- **Ham:** legitimate messages
- **Spam:** unwanted messages

After removing 403 duplicate records, the dataset contains 5,169 messages.

| Category | Messages | Percentage |
| --- | ---: | ---: |
| Ham | 4,516 | 87.37% |
| Spam | 653 | 12.63% |

The dataset is imbalanced, so precision is an important metric: incorrectly marking legitimate messages as spam can be costly.

## Machine Learning Workflow

```text
SMS Dataset
    ↓
Data Cleaning and EDA
    ↓
Text Preprocessing
    ↓
TF-IDF Vectorization
    ↓
Train/Test Split
    ↓
Model Training and Evaluation
    ↓
Multinomial Naive Bayes
    ↓
Streamlit Application
```

### 1. Data Cleaning and Exploratory Data Analysis

- Removed unnecessary columns and duplicate messages.
- Encoded the target labels: Ham = 0, Spam = 1.
- Analyzed class distribution.
- Compared character, word and sentence counts.
- Visualized frequently occurring words using word clouds.

### 2. Text Preprocessing

NLTK is used to transform raw messages through:

1. Lowercasing
2. Tokenization
3. Removal of non-alphanumeric tokens
4. English stopword removal
5. Porter stemming

### 3. Feature Extraction

The processed text is converted into numerical features using TF-IDF (Term Frequency–Inverse Document Frequency).

```python
TfidfVectorizer(max_features=3000)
```

The resulting feature matrix has dimensions **5,169 × 3,000**.

### 4. Model Training and Evaluation

The notebook uses an 80:20 train-test split with `random_state=2` and compares multiple classification algorithms.

| Model | Accuracy | Precision |
| --- | ---: | ---: |
| Multinomial Naive Bayes | 97.10% | 100% |
| Bernoulli Naive Bayes | 98.36% | 99.19% |
| Random Forest | 97.58% | 98.29% |
| Support Vector Classifier | 97.58% | 97.48% |
| Logistic Regression | 95.84% | 97.03% |
| Soft Voting Classifier | 98.16% | 99.17% |
| Stacking Classifier | 98.07% | 94.70% |

Multinomial Naive Bayes was selected for deployment because it achieved 100% precision on this particular test set while maintaining high accuracy.

### Confusion Matrix — Multinomial Naive Bayes

| Actual / Predicted | Ham | Spam |
| --- | ---: | ---: |
| Ham | 896 | 0 |
| Spam | 30 | 108 |

The model correctly classified all 896 legitimate messages in this test set and identified 108 out of 138 spam messages. It missed 30 spam messages.

**Note:** These are single-split notebook results, not independently validated performance. The vectorizer was fitted before splitting the data, so data leakage may affect the estimates.

## Tech Stack

- **Python** — programming language
- **Pandas and NumPy** — data processing
- **NLTK** — natural language processing
- **Scikit-learn** — feature extraction and machine learning
- **Matplotlib and Seaborn** — data visualization
- **WordCloud** — word frequency visualization
- **XGBoost** — classifier experimentation
- **Streamlit** — web application and deployment
- **Pickle** — model serialization

## Project Structure

```text
Spam-Detection/
├── app.py
├── main.py
├── model.pkl
├── vectorizer.pkl
├── requirements.txt
├── .gitignore
└── README.md
```

- `app.py` — Streamlit application.
- `model.pkl` — trained Multinomial Naive Bayes model.
- `vectorizer.pkl` — fitted TF-IDF vectorizer.
- `requirements.txt` — project dependencies.

## Installation and Usage

### Clone the repository

```bash
git clone https://github.com/Dhruvgupta0908/Spam-Detection.git
cd Spam-Detection
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the application

```bash
streamlit run app.py
```

Enter an SMS message into the application and click the prediction button to classify it.

## Future Improvements

- Fit TF-IDF only on training data to prevent data leakage.
- Use stratified cross-validation for more reliable evaluation.
- Report recall and F1-score alongside precision and accuracy.
- Experiment with word and character n-grams.
- Add a separate held-out test set.
- Package preprocessing and classification in a Scikit-learn pipeline.
- Monitor performance on real-world messages.

## Links

- [Live Application](https://spam-detection-xabwzs9q4uvfdu9jzh3udj.streamlit.app/)
- [GitHub Repository](https://github.com/Dhruvgupta0908/Spam-Detection)

---
