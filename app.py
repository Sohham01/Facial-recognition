"""Real-time facial emotion recognition over an OpenCV webcam stream.

Matches the 5-class FER-2013 DCNN saved in ``model/emotion_model.h5``
(0: Angry, 1: Happy, 2: Sad, 3: Surprise, 4: Neutral; 74.7% held-out
validation accuracy, 0.74 Macro F1 across 3,022 FER-2013 validation samples).
Automatically supports 7-class checkpoints if a 7-output model is provided.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from tensorflow.keras.models import load_model

LABELS_5 = ["Angry", "Happy", "Sad", "Surprise", "Neutral"]
LABELS_7 = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]

MEME_PATHS = {
    "Angry": "memes/angry.jpeg",
    "Disgust": "memes/disgust.jpeg",
    "Fear": "memes/fear.jpeg",
    "Happy": "memes/happy.jpeg",
    "Sad": "memes/sad.jpeg",
    "Surprise": "memes/surprised.jpeg",
    "Neutral": "memes/neutral.jpeg",
}


def resolve_labels(num_outputs: int) -> list[str]:
    if num_outputs == 5:
        return LABELS_5
    if num_outputs == 7:
        return LABELS_7
    return [f"Class {idx}" for idx in range(num_outputs)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Real-time CNN facial emotion detection using OpenCV."
    )
    parser.add_argument(
        "--model",
        default="model/emotion_model.h5",
        help="Path to the trained Keras .h5 model file.",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="OpenCV webcam device index (default: 0).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=2.0,
        help="Seconds between meme window updates (default: 2.0).",
    )
    parser.add_argument(
        "--no-memes",
        action="store_true",
        help="Disable the sidecar reaction-meme popup window.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    model_path = Path(args.model)
    if not model_path.exists():
        print(f"Error: model file not found at {model_path}", file=sys.stderr)
        return 1

    model = load_model(str(model_path))
    num_outputs = int(model.output_shape[-1])
    emotion_labels = resolve_labels(num_outputs)
    emotion_count = {label: 0 for label in emotion_labels}

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"Error: could not open camera index {args.camera}.", file=sys.stderr)
        return 1

    last_emotion: str | None = None
    last_change_time = 0.0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

            for (x, y, w, h) in faces:
                roi = gray[y : y + h, x : x + w]
                roi = cv2.resize(roi, (48, 48)).reshape(1, 48, 48, 1) / 255.0

                preds = model.predict(roi, verbose=0)[0]
                best_idx = int(np.argmax(preds))
                emotion = emotion_labels[best_idx]
                confidence = float(preds[best_idx]) * 100.0
                emotion_count[emotion] += 1

                cv2.rectangle(frame, (x, y), (x + w, y + h), (80, 220, 140), 2)
                cv2.putText(
                    frame,
                    f"{emotion} ({confidence:.0f}%)",
                    (x, max(24, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (80, 220, 140),
                    2,
                )

                now = time.time()
                if (
                    not args.no_memes
                    and emotion != last_emotion
                    and now - last_change_time > args.delay
                ):
                    meme_file = MEME_PATHS.get(emotion)
                    if meme_file and Path(meme_file).exists():
                        meme = cv2.imread(meme_file)
                        if meme is not None:
                            cv2.imshow("Emotion Meme", cv2.resize(meme, (350, 350)))
                    last_emotion = emotion
                    last_change_time = now

            chart_width = max(360, len(emotion_labels) * 76 + 30)
            chart = np.zeros((300, chart_width, 3), dtype=np.uint8)
            max_val = max(emotion_count.values()) + 1
            for idx, emo in enumerate(emotion_labels):
                bar_height = int((emotion_count[emo] / max_val) * 240)
                x0 = idx * 76 + 24
                cv2.rectangle(chart, (x0, 275), (x0 + 42, 275 - bar_height), (235, 235, 235), -1)
                cv2.putText(
                    chart,
                    emo[:4],
                    (x0, 293),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (235, 235, 235),
                    1,
                )

            cv2.imshow("Emotion Frequency", chart)
            cv2.imshow("Webcam", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
