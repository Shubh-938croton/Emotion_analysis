# import joblib
# import streamlit as st

# model = joblib.load("./lr_model_tf.pkl")
# vectorizor = joblib.load("./vectorizer.pkl")

# st.tile("😊 Emotion Detection")

import streamlit as st
import joblib
import os

# -------------------------------
# Page Configuration
# -------------------------------
st.set_page_config(
    page_title="Emotion Detection",
    page_icon="😊",
    layout="centered"
)

# -------------------------------
# Load Model and Vectorizer
# -------------------------------
@st.cache_resource
def load_model():
    path = os.path.dirname(__file__)

    model = joblib.load(os.path.join(path, "lr_model_tf.pkl"))
    vectorizor = joblib.load(os.path.join(path, "vectorizer.pkl"))

    return model, vectorizor


model, vectorizor = load_model()

# -------------------------------
# Emotion Emojis
# -------------------------------
emojis = {
    "joy": "😊",
    "sadness": "😢",
    "anger": "😡",
    "fear": "😨",
    "love": "❤️",
    "surprise": "😲"
}

# -------------------------------
# Main UI
# -------------------------------
st.title("😊 Emotion Detection System")

st.write(
    "This application uses Natural Language Processing "
    "and Machine Learning to detect emotions from text."
)

st.divider()

# -------------------------------
# User Input
# -------------------------------
user_input = st.text_area(
    "Enter your text:",
    placeholder="I am feeling very happy today!",
    height=150
)

# -------------------------------
# Prediction
# -------------------------------
if st.button("Detect Emotion", use_container_width=True):

    if user_input.strip():

        # Apply the same preprocessing used during training here,
        # if your training data was preprocessed separately.

        # Convert text into TF-IDF features
        text_vector = vectorizor.transform([user_input])

        # Predict emotion
        prediction = model.predict(text_vector)[0]

        # Get emotion label
        emotion = str(prediction).lower()

        # Get corresponding emoji
        emoji = emojis.get(emotion, "🤔")

        # Display prediction
        st.success(f"{emoji} Predicted Emotion: {emotion.upper()}")

        # -------------------------------
        # Confidence Score
        # -------------------------------
        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(text_vector)[0]

            confidence = max(probabilities) * 100

            st.write(f"**Model Confidence:** {confidence:.2f}%")

            st.progress(int(confidence))

            # -------------------------------
            # Emotion Probabilities
            # -------------------------------
            st.subheader("Emotion Probabilities")

            emotion_probs = {
                str(label): float(prob)
                for label, prob in zip(model.classes_, probabilities)
            }

            st.bar_chart(emotion_probs)

    else:
        st.warning("⚠️ Please enter some text!")

# -------------------------------
# Footer
# -------------------------------
st.divider()

st.caption("Built with Python, Scikit-learn, NLP & Streamlit")

