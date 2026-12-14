# Facial Expression Recognition with YOLO

Route Academy AI/ML final project.

The app detects faces in a photo and classifies the expression of each face as one of 7 classes:
angry, disgust, fear, happy, neutral, sad, surprise.

How it works:
1. the YuNet face detector (built into OpenCV) finds the faces in the image
2. each face is cropped, converted to grayscale and resized to 48x48 (like the training data)
3. a YOLO11 classification model (`yolo11n-cls`, pretrained on ImageNet and fine-tuned on FER2013) predicts the expression

The Streamlit app accepts an uploaded image or a photo from the camera and shows the predicted
expression of every face with its confidence and the probability of each class.

**Demo:** https://fer-yolo-motharwat.streamlit.app (Streamlit Community Cloud)

## Dataset

[FER2013](https://www.kaggle.com/datasets/msambare/fer2013): about 35,000 grayscale 48x48 face images,
split into `train` and `test` folders with one folder per class. The classes are imbalanced
(disgust has only a few hundred images). The notebook downloads it with `kagglehub` and creates a
validation split (10% of train), so no manual download is needed.

## Model

| Model | Notes |
| --- | --- |
| Baseline | `yolo11n-cls.yaml`, same architecture with random weights, 10 epochs |
| Final | `yolo11n-cls.pt` pretrained, fine-tuned with AdamW, learning rate picked from 2 values, 40 epochs, best epoch kept |

Metrics are accuracy and macro F1 (macro F1 because of the class imbalance).

## Results

Test set (7,178 images):

| Model | Accuracy | Macro F1 |
| --- | --- | --- |
| Baseline (no pretraining, 10 epochs) | 0.540 | 0.479 |
| YOLO11n-cls fine-tuned (lr 0.001, 40 epochs) | 0.676 | 0.666 |

Per class F1 of the final model: happy 0.88, surprise 0.78, disgust 0.72, neutral 0.64, angry 0.61,
sad 0.54, fear 0.48. Fear and sad are the hardest classes. The most common mistakes are
fear predicted as sad, sad predicted as neutral and disgust predicted as angry.

## Project structure

```
facial_expression_recognition/
├── app.py                              Streamlit app
├── facial_expression_recognition.ipynb EDA, preprocessing, training, evaluation, export
├── model/
│   ├── __init__.py
│   ├── predict.py                      loads the model, inference(data)
│   ├── preprocess.py                   face detection, crop, grayscale, resize
│   ├── fer_yolo_cls.pt                 trained YOLO model (created by the notebook)
│   └── face_detection_yunet_2023mar.onnx  face detector (from opencv_zoo)
├── requirements.txt
├── packages.txt                        system package for OpenCV on Streamlit Cloud
└── README.md
```

## Setup

Tested with Python 3.11.

```bash
git clone https://github.com/motharwat258/facial-expression-recognition.git
cd facial-expression-recognition
python -m venv .venv
```

Activate the environment:

```bash
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

## Training

Run `facial_expression_recognition.ipynb` from top to bottom. A GPU is recommended (Google Colab works).
`requirements.txt` installs the CPU version of PyTorch (enough for the app). To train on your own NVIDIA GPU,
install the CUDA version from [pytorch.org](https://pytorch.org/get-started/locally/).
At the end it saves `model/fer_yolo_cls.pt`.
If you train on Colab, download that file and put it in the `model/` folder.

## Running the app

```bash
streamlit run app.py
```

Then open http://localhost:8501.

## Limitations

- FER2013 is a hard dataset with some noisy labels, so the model makes mistakes, mainly fear/sad, sad/neutral and disgust/angry.
- The model was trained on FER2013 crops, while the app crops faces with YuNet. The crops are framed a bit differently,
  so results on real photos can be a little lower than the test score.
- Face detection uses YuNet with a confidence threshold of 0.8. I first used a Haar cascade, but it put boxes on things
  that were not faces. Very small, blurry or side faces can still be missed. If no face is found the app says so and predicts nothing.
- The prediction is the visible facial expression only. It should not be taken as proof of a person's real emotional state.

## Team

| Member | Contributions |
| --- | --- |
| Mohamed Tharwat | Everything: data exploration, preprocessing, model training and evaluation, Streamlit app, README |
