from pathlib import Path

from ultralytics import YOLO

from model.preprocess import to_gray, detect_faces, crop_face

MODEL_PATH = Path(__file__).resolve().parent / "fer_yolo_cls.pt"
IMG_SIZE = 128  # same imgsz used in training

model = None


def load():
    global model
    if model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(str(MODEL_PATH))
        model = YOLO(str(MODEL_PATH))
    return model


def inference(data):
    """data: image as a numpy array (RGB or grayscale).
    Returns one dict per face with box, label, confidence and all class probabilities."""
    model = load()

    gray = to_gray(data)
    boxes = detect_faces(gray)

    if not boxes:
        return []

    crops = [crop_face(gray, box) for box in boxes]
    predictions = model.predict(crops, imgsz=IMG_SIZE, verbose=False)

    results = []
    for box, r in zip(boxes, predictions):
        probs = r.probs.data.cpu().numpy()
        i = int(r.probs.top1)
        results.append({
            "box": box,
            "label": r.names[i],
            "confidence": float(probs[i]),
            "probabilities": {r.names[k]: float(v) for k, v in enumerate(probs)}
        })
    return results
