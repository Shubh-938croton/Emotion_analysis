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
# Emotion Mapping
# -------------------------------
# IMPORTANT: Change this mapping if your training labels differ.
emotion_map = {
    0: "fear",
    1: "sad",
    2: "love",
    3: "joy",
    4: "suprise",
    5: "anger"
}

# -------------------------------
# Emotion Emojis
# -------------------------------
emojis = {
    "fear": "😨",
    "sad": "😢",
    "love": "❤️",
    "joy": "😊",
    "suprise": "😲",
    "anger": "😡"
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

        # Convert text into TF-IDF features
        # Apply your training preprocessing first if needed.
        text_vector = vectorizor.transform([user_input])

        # Predict emotion
        prediction = model.predict(text_vector)[0]

        # Convert numerical label into emotion name
        if isinstance(prediction, (int, float)) or str(prediction).isdigit():
            emotion = emotion_map.get(int(prediction), "unknown")
        else:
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

            # Probability of predicted class
            class_index = list(model.classes_).index(prediction)
            confidence = float(probabilities[class_index]) * 100

            st.write(f"**Model Confidence:** {confidence:.2f}%")

            st.progress(min(max(int(confidence), 0), 100))

            # -------------------------------
            # Emotion Probabilities
            # -------------------------------
            st.subheader("Emotion Probabilities")

            emotion_probs = {}

            for label, prob in zip(model.classes_, probabilities):

                # Convert numerical labels into emotion names
                if str(label).isdigit():
                    emotion_name = emotion_map.get(int(label), str(label))
                else:
                    emotion_name = str(label).lower()

                emotion_probs[emotion_name.capitalize()] = float(prob)

            st.bar_chart(emotion_probs)

    else:
        st.warning("⚠️ Please enter some text!")

# -------------------------------
# Footer
# -------------------------------
st.divider()

st.caption("Built with Python, Scikit-learn, NLP & Streamlit")