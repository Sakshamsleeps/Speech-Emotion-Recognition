"""Streamlit web app for Speech Emotion Recognition."""

from __future__ import annotations

import io

import streamlit as st

from src.predict import check_clip, load_model, predict

MAX_FILE_BYTES = 10 * 1024 * 1024  # 10 MB
LOW_CONFIDENCE_THRESHOLD = 0.50

st.set_page_config(page_title="Speech Emotion Recognition", page_icon="🎙️", layout="centered")


@st.cache_resource
def get_model():
    """Load the ONNX emotion model once and reuse it across requests."""
    return load_model()


def main() -> None:
    """Render the Streamlit interface for recording or uploading short speech clips."""
    st.title("Speech Emotion Recognition")
    st.write("Record a short speech clip or upload an audio file to predict one of 6 emotions.")

    st.info(
        "Note: Trained on acted English speech (RAVDESS and CREMA-D); "
        "not for medical, hiring, or surveillance decisions. "
        "The app does not save audio."
    )

    input_mode = st.radio(
        "Choose how to provide audio",
        ["Record with microphone", "Upload audio file"],
        horizontal=True,
    )

    audio_bytes: bytes | None = None
    if input_mode == "Record with microphone":
        recorded = st.audio_input("Record a short speech clip (at least 1 second)")
        if recorded is not None:
            audio_bytes = recorded.getvalue()
    else:
        uploaded = st.file_uploader(
            "Upload WAV, MP3, OGG, or FLAC (max 10 MB)",
            type=["wav", "mp3", "ogg", "flac"],
        )
        if uploaded is not None:
            if uploaded.size > MAX_FILE_BYTES:
                st.error("File exceeds the 10 MB limit. Please upload a smaller clip.")
                return
            audio_bytes = uploaded.getvalue()

    if not audio_bytes:
        return

    st.subheader("Clip Playback")
    st.audio(audio_bytes)

    ok, warning_msg, _ = check_clip(io.BytesIO(audio_bytes))
    if not ok:
        st.warning(warning_msg)
        return

    model_session = get_model()
    with st.spinner("Analyzing speech emotion..."):
        probs = predict(io.BytesIO(audio_bytes), session=model_session)

    top_emotion = max(probs, key=probs.get)
    top_prob = probs[top_emotion]

    st.subheader("Prediction")
    st.metric("Top Emotion", top_emotion.capitalize(), f"{top_prob * 100:.1f}% confidence")

    if top_prob < LOW_CONFIDENCE_THRESHOLD:
        st.warning(
            f"The model is unsure (top confidence is {top_prob * 100:.1f}%, below 50%). "
            "Try another clip with clearer emotional expression."
        )
    else:
        st.success(f"Predicted emotion: **{top_emotion.capitalize()}** ({top_prob * 100:.1f}% confidence)")

    st.subheader("All 6 Emotion Probabilities")
    chart_data = {emotion.capitalize(): prob for emotion, prob in probs.items()}
    st.bar_chart(chart_data, y_label="Probability")


if __name__ == "__main__":
    main()
