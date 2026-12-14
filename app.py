import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from model.predict import inference

st.set_page_config(page_title="Facial Expression Recognition")

st.title("Facial Expression Recognition")
st.write(
    "Upload a photo or take one with your camera. The app finds the faces and predicts the expression "
    "of each one: angry, disgust, fear, happy, neutral, sad or surprise."
)
st.caption("The model only predicts the visible facial expression. It is not proof of how a person actually feels.")

source = st.radio("Input", ["Upload an image", "Use the camera"], horizontal=True)

if source == "Upload an image":
    file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])
else:
    file = st.camera_input("Take a photo")

if file is not None:
    # exif_transpose: phone photos are often saved sideways with a "rotate" tag
    image = np.array(ImageOps.exif_transpose(Image.open(file)).convert("RGB"))

    try:
        results = inference(image)
    except FileNotFoundError as e:
        st.error(f"Model not found: {e}. Run the notebook first and put fer_yolo_cls.pt in the model/ folder.")
        st.stop()

    if not results:
        st.image(image)
        st.warning("No face found. Try a clear, front-facing photo with good lighting.")
        st.stop()

    # draw a numbered box on every face
    annotated = image.copy()
    thickness = max(2, image.shape[1] // 300)
    for n, r in enumerate(results, start=1):
        x, y, w, h = r["box"]
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 200, 0), thickness)
        cv2.putText(annotated, f"{n}: {r['label']}", (x, max(y - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, min(max(0.6, w / 250), 1.2), (0, 200, 0), thickness)

    st.image(annotated, caption=f"{len(results)} face(s)")

    for n, r in enumerate(results, start=1):
        st.subheader(f"Face {n}: {r['label']}")
        st.write(f"Confidence: {r['confidence'] * 100:.1f}%")
        st.progress(r["confidence"])

        probs = pd.DataFrame({"Probability": r["probabilities"]})
        st.bar_chart(probs)
