# Real-Time ASL Interpreter

A Python computer vision and machine learning application that recognizes static American Sign Language (ASL) fingerspelling letters (A–Y, excluding motion-based J and Z) from a webcam feed and converts them into text and speech in real time.

## Project Structure

```text
.
├── sign_mnist_train/
│   └── sign_mnist_train.csv
├── sign_mnist_test/
│   └── sign_mnist_test.csv
├── requirements.txt
├── train_model.py
├── realtime_interpreter.py
└── generate_charts.py
```

## Setup

1. Make sure you have Python 3.10+ installed.
2. Download the [Sign Language MNIST](https://www.kaggle.com/datasets/datamunge/sign-language-mnist) dataset and place the CSV files in `sign_mnist_train/` and `sign_mnist_test/` as shown above.
3. Install the required packages:

```bash
pip install -r requirements.txt
```

*(If you run into a NumPy/Matplotlib version error, run `pip install --upgrade matplotlib`.)*

## How to Run

### 1. Train the CNN Model
Trains the CNN on Sign Language MNIST and saves `asl_cnn_model.h5`:

```bash
python train_model.py
```

### 2. Run the Real-Time Interpreter
Opens your webcam, tracks your hand with MediaPipe, predicts letters with the trained CNN, and reads words aloud:

```bash
python realtime_interpreter.py
```

*Note: On the first run, the script automatically downloads `hand_landmarker.task`. On macOS, allow webcam access when prompted.*

### 3. Generate Evaluation Charts (Optional)
Evaluates `asl_cnn_model.h5` on the test set and saves charts (confusion matrix, training curves, sample grid) to `presentation_charts/`:

```bash
python generate_charts.py
```

## Controls

- **SPACE** – Add a space and speak the last word
- **ENTER / RETURN** – Speak the full sentence
- **BACKSPACE / DELETE** – Delete the last character
- **C** – Clear the current sentence
- **Q** – Quit

## Tips for Best Results

- Hold each sign steady for ~1 second until it locks into the text bar.
- To type a double letter (like `LL`), briefly lower your hand out of frame between letters.
- Use good lighting and a plain background for more accurate predictions.
