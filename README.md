# Facial Emotion Recognition

Real-time facial expression classifier trained on the **FER-2013** dataset using a custom Deep Convolutional Neural Network (DCNN) in **TensorFlow / Keras** and deployed over live **OpenCV** webcam video streams with a live frequency chart and optional reaction-meme pairing.

## Model Evaluation (Held-Out FER-2013 Validation Split, `n = 3,022`)

Trained in [`notebooks/training.ipynb`](notebooks/training.ipynb) on `30,219` grayscale `48×48` FER-2013 samples across five primary emotion classes using `ELU` activations, `he_normal` initialization, `BatchNormalization`, `Dropout`, and early stopping (best weights restored at epoch `36`):

| Emotion Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Anger** (`0`) | 0.67 | 0.67 | 0.67 | 495 |
| **Happiness** (`1`) | 0.91 | 0.85 | **0.88** | 899 |
| **Sadness** (`2`) | 0.68 | 0.58 | 0.63 | 608 |
| **Surprise** (`3`) | 0.81 | 0.83 | **0.82** | 400 |
| **Neutral** (`4`) | 0.63 | 0.77 | 0.69 | 620 |
| **Overall / Macro** | **0.74** | **0.74** | **0.74** | **3,022** (`74.7%` acc) |

*Note: `Disgust` (547 samples in FER-2013) and `Fear` were excluded during training to address severe class imbalance; `app.py` inspects `model.output_shape[-1]` at runtime so both 5-class and 7-class checkpoints map cleanly.*

## Features

- Real-time face localization with OpenCV Haar Cascade (`haarcascade_frontalface_default.xml`)
- Live confidence-labeled bounding boxes over `48×48` normalized grayscale crops
- Live OpenCV bar chart tracking detected expression counts during a session
- Optional debounced reaction-meme overlay (`--no-memes` to disable)

## Project Structure

```text
Facial-recognition/
├── app.py                   # Real-time webcam inference CLI (--camera, --delay, --no-memes)
├── model/emotion_model.h5   # Trained 5-class FER-2013 DCNN weights
├── memes/                   # Reaction images per expression class
├── notebooks/training.ipynb # Full preprocessing, DCNN training & confusion matrix evaluation
├── Project_Report.pdf       # Project write-up and methodology
└── requirements.txt
```

## Quickstart

```bash
git clone https://github.com/Sohham01/Facial-recognition.git
cd Facial-recognition
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# Run live webcam classifier (press Q to exit)
python app.py

# Optional flags: disable meme popup or choose another camera index
python app.py --no-memes --camera 0
```
