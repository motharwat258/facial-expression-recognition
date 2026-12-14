from pathlib import Path

import cv2

IMG_SIZE = 48
MAX_DETECT_SIZE = 1280  # big photos are shrunk to this before face detection
YUNET_PATH = Path(__file__).resolve().parent / "face_detection_yunet_2023mar.onnx"

# YuNet face detector (built into OpenCV, model file from opencv_zoo)
# it was more accurate than the Haar cascade, which put boxes on things that were not faces
face_detector = cv2.FaceDetectorYN.create(str(YUNET_PATH), "", (320, 320), score_threshold=0.8)


def to_gray(image):
    # image comes from PIL / streamlit as RGB (or RGBA)
    if image.ndim == 2:
        return image
    if image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def run_yunet(gray, scale):
    # YuNet needs a 3 channel image and the input size of each new image
    h, w = gray.shape[:2]
    small = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else gray
    bgr = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
    face_detector.setInputSize((small.shape[1], small.shape[0]))
    _, faces = face_detector.detect(bgr)
    return faces


def detect_faces(gray):
    h, w = gray.shape[:2]

    # YuNet misses very large faces (e.g. a 12MP phone photo), so detect on a smaller copy first
    # and scale the boxes back. If that finds nothing, try full size (for small faces in big photos)
    scale = min(1.0, MAX_DETECT_SIZE / max(h, w))
    faces = run_yunet(gray, scale)
    if faces is None and scale < 1:
        scale = 1.0
        faces = run_yunet(gray, scale)
    if faces is None:
        return []

    boxes = []
    for face in faces:
        # face = x, y, w, h, 5 landmarks, score
        x, y, bw, bh = face[:4] / scale
        # clip to the image, the box can go a bit outside the border
        x1, y1 = max(0, int(x)), max(0, int(y))
        x2, y2 = min(w, int(x + bw)), min(h, int(y + bh))
        if x2 - x1 > 10 and y2 - y1 > 10:
            boxes.append((x1, y1, x2 - x1, y2 - y1))
    return boxes


def crop_face(gray, box):
    # make the crop look like a FER2013 image: grayscale 48x48
    # then back to 3 channels because YOLO expects BGR images
    x, y, w, h = box
    face = gray[y:y + h, x:x + w]
    face = cv2.resize(face, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(face, cv2.COLOR_GRAY2BGR)
