import cv2
import pytesseract
import numpy as np
import re
from PIL import Image

# Path to tesseract
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


# -------------------------
# IMAGE VALIDATION
# -------------------------
def validate_image(uploaded_file):

    file_type = uploaded_file.type

    if file_type not in ["image/jpeg", "image/png"]:
        return False

    img = Image.open(uploaded_file)
    width, height = img.size

    if width < 200 or height < 200:
        return False

    return True


# -------------------------
# FACE DETECTION
# -------------------------
def detect_face(image):

    face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    return len(faces)


# -------------------------
# TEXT EXTRACTION (BETTER OCR)
# -------------------------
import easyocr
import cv2

# initialize OCR reader
reader = easyocr.Reader(['en'], gpu=False)

def extract_text(image):

    # resize for better OCR
    image = cv2.resize(image, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

    # convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # remove noise
    blur = cv2.GaussianBlur(gray, (5,5), 0)

    # threshold
    thresh = cv2.adaptiveThreshold(
        blur,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11,
        2
    )

    # run EasyOCR
    results = reader.readtext(thresh)

    text_list = []

    for (bbox, text, prob) in results:
        if prob > 0.4:
            text_list.append(text)

    final_text = "\n".join(text_list)

    return final_text
    # OCR configuration
    config = "--oem 3 --psm 6"

    text = pytesseract.image_to_string(thresh, config=config)

    return text


# -------------------------
# AADHAAR NUMBER DETECTION
# -------------------------
def detect_aadhaar(text):

    aadhaar = re.findall(r"\d{4}\s\d{4}\s\d{4}", text)

    if aadhaar:
        return aadhaar[0]

    return None


# -------------------------
# TAMPERING DETECTION
# -------------------------
def tampering_check(image):

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    variance = cv2.Laplacian(gray, cv2.CV_64F).var()

    if variance < 50:
        return True
    else:
        return False


# -------------------------
# FRAUD RISK ANALYSIS
# -------------------------
def generate_report(valid, faces, text, tamper):

    score = 0

    if not valid:
        return -3, "HIGH RISK (Invalid Image)"

    if faces == 0:
        score -= 2
    else:
        score += 2

    if len(text) < 30:
        score -= 1
    else:
        score += 1

    if tamper:
        score -= 2

    if score >= 3:
        risk = "LOW RISK (Likely Genuine)"
    elif score >= 1:
        risk = "MEDIUM RISK"
    else:
        risk = "HIGH RISK (Suspicious)"

    return score, risk