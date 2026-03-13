import streamlit as st
import cv2
import numpy as np
from PIL import Image
from utils import validate_image, detect_face, extract_text, tampering_check, generate_report

st.title("ID Document Forgery Detection System")

uploaded_file = st.file_uploader("Upload ID Image", type=["jpg","jpeg","png"])

if uploaded_file:

    image = Image.open(uploaded_file)
    st.image(image)

    image_np = np.array(image)
    image_cv = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)

    valid = validate_image(uploaded_file)
    faces = detect_face(image_cv)
    text = extract_text(image_cv)   # ← FIXED
    tamper = tampering_check(image_cv)

    score, risk = generate_report(valid, faces, text, tamper)

    st.subheader("Fraud Detection Report")

    st.write("Image Valid:", valid)

    if faces == 0:
        st.warning("No face detected in the document")
    else:
        st.write("Faces Detected:", faces)

    st.write("Extracted Text Length:", len(text))
    st.write("Possible Tampering:", tamper)

    st.subheader("Extracted Text")
    st.write(text)

    st.subheader("Final Risk Assessment")
    st.success(risk)