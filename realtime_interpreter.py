import os
import ssl
import time
import platform
import subprocess
import threading
import queue
import urllib.request
from collections import deque

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import tensorflow as tf

# Configuration
MODEL_PATH = "asl_cnn_model.h5"
HAND_LANDMARKER_PATH = "hand_landmarker.task"
HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
CONFIDENCE_THRESHOLD = 0.75
STABILITY_FRAMES = 18  # Consistent frames required to lock in a letter
PADDING = 30           # Pixels of padding around the hand bounding box
IS_MACOS = platform.system() == "Darwin"

# Sign Language MNIST labels (0-24, skipping 9 for J and 25 for Z)
LABEL_MAP = {
    0: "A", 1: "B", 2: "C", 3: "D", 4: "E", 5: "F", 6: "G", 7: "H", 8: "I",
    10: "K", 11: "L", 12: "M", 13: "N", 14: "O", 15: "P", 16: "Q", 17: "R",
    18: "S", 19: "T", 20: "U", 21: "V", 22: "W", 23: "X", 24: "Y"
}

# Standard 21-point MediaPipe hand skeleton connections
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (5, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (9, 13), (13, 14), (14, 15), (15, 16), # Ring
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)  # Pinky & Palm
]


def ensure_hand_landmarker_model():
    """Download the MediaPipe HandLandmarker model bundle once if missing."""
    if os.path.exists(HAND_LANDMARKER_PATH):
        return

    print(f"Downloading {HAND_LANDMARKER_PATH}...")
    try:
        try:
            import certifi
            context = ssl.create_default_context(cafile=certifi.where())
        except ImportError:
            context = ssl.create_default_context()

        with urllib.request.urlopen(HAND_LANDMARKER_URL, context=context) as resp:
            with open(HAND_LANDMARKER_PATH, "wb") as out_file:
                out_file.write(resp.read())
        print("Download complete.")
    except Exception as err:
        raise RuntimeError(
            f"Could not download {HAND_LANDMARKER_PATH} automatically ({err}). "
            f"Download it manually from:\n{HAND_LANDMARKER_URL}\n"
            f"and save it in the same folder as realtime_interpreter.py."
        ) from err


def draw_hand_skeleton(frame, hand_landmarks, w, h):
    """Draw the 21 hand landmarks and bone connections using OpenCV."""
    points = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks]
    for start_idx, end_idx in HAND_CONNECTIONS:
        cv2.line(frame, points[start_idx], points[end_idx], (255, 255, 255), 2, cv2.LINE_AA)
    for pt in points:
        cv2.circle(frame, pt, 4, (0, 200, 255), -1, cv2.LINE_AA)


# --- Threaded Text-to-Speech Worker ---
speech_queue = queue.Queue()

def tts_worker():
    engine = None
    if not IS_MACOS:
        import pyttsx3
        engine = pyttsx3.init()
        engine.setProperty("rate", 160)

    while True:
        text = speech_queue.get()
        if text is None:
            break
        try:
            if IS_MACOS:
                subprocess.run(["say", "-r", "175", text], check=False)
            elif engine is not None:
                engine.say(text)
                engine.runAndWait()
        except Exception as err:
            print(f"TTS error: {err}")
        finally:
            speech_queue.task_done()

tts_thread = threading.Thread(target=tts_worker, daemon=True)
tts_thread.start()

def speak(text):
    cleaned = text.strip()
    if cleaned:
        speech_queue.put(cleaned)


# --- Main Interpreter ---
def main():
    ensure_hand_landmarker_model()

    print("Loading trained CNN model...")
    model = tf.keras.models.load_model(MODEL_PATH)

    base_options = python.BaseOptions(model_asset_path=HAND_LANDMARKER_PATH)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.7,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam. Check macOS Camera permissions.")
        speech_queue.put(None)
        return

    prediction_buffer = deque(maxlen=STABILITY_FRAMES)
    sentence = ""
    last_added_letter = ""
    last_timestamp_ms = 0

    print("\nControls:")
    print("  [SPACE]     - Add space & speak last word")
    print("  [RETURN]    - Speak full sentence")
    print("  [DELETE]    - Delete last character")
    print("  [C]         - Clear sentence")
    print("  [Q]         - Quit\n")

    try:
        with vision.HandLandmarker.create_from_options(options) as landmarker:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame = cv2.flip(frame, 1)
                clean_frame = frame.copy()
                h, w, _ = frame.shape

                rgb_frame = np.ascontiguousarray(cv2.cvtColor(clean_frame, cv2.COLOR_BGR2RGB))
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

                # MediaPipe VIDEO mode requires strictly increasing timestamps in ms
                timestamp_ms = max(int(time.monotonic() * 1000), last_timestamp_ms + 1)
                last_timestamp_ms = timestamp_ms
                results = landmarker.detect_for_video(mp_image, timestamp_ms)

                current_letter = ""
                confidence = 0.0

                if results.hand_landmarks:
                    hand_landmarks = results.hand_landmarks[0]

                    x_coords = [int(lm.x * w) for lm in hand_landmarks]
                    y_coords = [int(lm.y * h) for lm in hand_landmarks]

                    x_min = max(0, min(x_coords) - PADDING)
                    y_min = max(0, min(y_coords) - PADDING)
                    x_max = min(w, max(x_coords) + PADDING)
                    y_max = min(h, max(y_coords) + PADDING)

                    side = max(x_max - x_min, y_max - y_min)
                    cx, cy = (x_min + x_max) // 2, (y_min + y_max) // 2

                    sq_x1 = max(0, cx - side // 2)
                    sq_y1 = max(0, cy - side // 2)
                    sq_x2 = min(w, sq_x1 + side)
                    sq_y2 = min(h, sq_y1 + side)

                    if sq_x2 > sq_x1 and sq_y2 > sq_y1:
                        hand_crop = clean_frame[sq_y1:sq_y2, sq_x1:sq_x2]
                        gray = cv2.cvtColor(hand_crop, cv2.COLOR_BGR2GRAY)
                        resized = cv2.resize(gray, (28, 28), interpolation=cv2.INTER_AREA)
                        input_tensor = resized.reshape(1, 28, 28, 1).astype("float32") / 255.0

                        # Show CNN input preview in top-right corner
                        if w >= 140 and h >= 140:
                            preview = cv2.resize(resized, (112, 112), interpolation=cv2.INTER_NEAREST)
                            frame[10:122, w - 122:w - 10] = cv2.cvtColor(preview, cv2.COLOR_GRAY2BGR)
                            cv2.rectangle(frame, (w - 122, 10), (w - 10, 122), (255, 255, 255), 1)
                            cv2.putText(
                                frame, "CNN Input", (w - 120, 140),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1
                            )

                        preds = model.predict(input_tensor, verbose=0)[0]
                        class_id = int(np.argmax(preds))
                        confidence = float(preds[class_id])

                        if confidence >= CONFIDENCE_THRESHOLD and class_id in LABEL_MAP:
                            current_letter = LABEL_MAP[class_id]
                            prediction_buffer.append(current_letter)

                            if (
                                len(prediction_buffer) == STABILITY_FRAMES
                                and len(set(prediction_buffer)) == 1
                                and current_letter != last_added_letter
                            ):
                                sentence += current_letter
                                last_added_letter = current_letter
                                prediction_buffer.clear()
                        else:
                            prediction_buffer.clear()

                    draw_hand_skeleton(frame, hand_landmarks, w, h)
                    cv2.rectangle(frame, (sq_x1, sq_y1), (sq_x2, sq_y2), (0, 255, 0), 2)

                    label_text = f"{current_letter} ({confidence * 100:.0f}%)" if current_letter else "..."
                    cv2.putText(
                        frame, label_text, (sq_x1, max(30, sq_y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2
                    )
                else:
                    last_added_letter = ""
                    prediction_buffer.clear()

                # Bottom text banner
                cv2.rectangle(frame, (0, h - 65), (w, h), (30, 30, 30), -1)
                cv2.putText(
                    frame, f"Text: {sentence}", (15, h - 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2
                )

                cv2.imshow("ASL Real-Time Interpreter", frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord(" "):
                    words = sentence.strip().split(" ")
                    if words and words[-1]:
                        speak(words[-1])
                    sentence += " "
                    last_added_letter = ""
                elif key in (10, 13):
                    speak(sentence)
                elif key in (8, 127):
                    sentence = sentence[:-1]
                    last_added_letter = ""
                elif key == ord("c"):
                    sentence = ""
                    last_added_letter = ""
    finally:
        speech_queue.put(None)
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()