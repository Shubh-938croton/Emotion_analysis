# 😊 Emotion Detection Using NLP and Machine Learning

A machine learning-based web application that detects emotions from text using Natural Language Processing (NLP). The application uses TF-IDF for text feature extraction and Logistic Regression for emotion classification, with an interactive interface built using Streamlit.

## 🚀 Project Overview

Emotion Detection is an NLP classification project that analyzes user-provided text and predicts the emotion expressed in it.

The model classifies text into six emotion categories:

- 😊 Joy
- 😢 Sad
- 😡 Anger
- 😨 Fear
- ❤️ Love
- 😲 Surprise

The main objective of this project is to understand how machine learning and NLP techniques can be used to analyze human emotions from textual data.

## ✨ Features

- Predicts emotions from user-input text.
- Classifies text into six emotion categories.
- Uses TF-IDF for text vectorization.
- Uses Logistic Regression for classification.
- Displays prediction confidence.
- Interactive web interface built with Streamlit.
- Simple and user-friendly interface.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| Scikit-learn | Machine learning |
| TF-IDF | Text feature extraction |
| Logistic Regression | Emotion classification |
| Joblib | Saving and loading trained models |
| Streamlit | Web application interface |

## 📂 Project Structure

```text
Emotion_Detection/
│
├── app.py                  # Streamlit application
├── lr_model_tf.pkl         # Trained Logistic Regression model
├── vectorizer.pkl          # Fitted TF-IDF vectorizer
├── README.md               # Project documentation
└── requirements.txt        # Project dependencies
```

*Note: Your actual project folder may contain additional files, such as datasets, notebooks, or training scripts.*

## ⚙️ How It Works

The project follows these steps:

1. **Text Input:** The user enters a sentence into the Streamlit application.
2. **Text Vectorization:** TF-IDF converts the input text into numerical features.
3. **Model Prediction:** The trained Logistic Regression model predicts the emotion.
4. **Confidence Score:** The application displays the prediction confidence.
5. **Output:** The predicted emotion is displayed on the web interface.

### Workflow

```text
        User Input
             |
             v
      Text Preprocessing
             |
             v
       TF-IDF Vectorizer
             |
             v
    Logistic Regression Model
             |
             v
      Emotion Prediction
             |
             v
       Confidence Score
             |
             v
       Streamlit Output
```

## 💻 Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the Project Directory

```bash
cd Emotion_Detection
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

If you don't have a `requirements.txt` file, install the required packages:

```bash
pip install streamlit pandas scikit-learn joblib
```

### 4. Run the Application

```bash
streamlit run app.py
```

### 5. Open the Application

Open the following URL in your browser:

```text
http://localhost:8501
```

## 🧪 Sample Predictions

| Input Text | Expected Emotion |
|---|---|
| I am extremely happy today! | Joy |
| I feel lonely and sad. | Sad |
| I am frustrated with everything. | Anger |
| I am scared about my future. | Fear |
| I love spending time with my family. | Love |
| Wow! I never expected this surprise! | Surprise |

*Note: These are example inputs and expected labels. Actual predictions depend on the trained model.*

## 📊 Model Evaluation

The Logistic Regression model can be evaluated using standard classification metrics:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

Example evaluation code:

```python
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

y_pred = model.predict(X_test_tfidf)

print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
```

**Model Performance:**

Add your actual evaluation results here after testing your trained model.

| Metric | Score |
|---|---|
| Accuracy | Add your result |
| Precision | Add your result |
| Recall | Add your result |
| F1-score | Add your result |

## 🔮 Future Improvements

- Improve model accuracy through better preprocessing and feature engineering.
- Experiment with advanced NLP models such as LSTM, BERT, and other transformer-based models.
- Improve handling of sarcasm and context-dependent sentences.
- Add support for multilingual emotion detection.
- Deploy the application online for public access.

## 🎯 Learning Outcomes

Through this project, I gained practical experience in:

- Natural Language Processing.
- Text preprocessing and feature extraction.
- TF