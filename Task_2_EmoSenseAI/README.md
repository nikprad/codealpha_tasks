# EmoSense AI

**Understand the Emotion Behind Every Voice.**

EmoSense AI is a professional speech emotion recognition application built for the CodeAlpha Machine Learning Internship, Task 2. It identifies eight emotions from human speech using MFCC-based features and a TensorFlow/Keras convolutional neural network.

## Project overview

The application provides dataset validation, actor-independent model evaluation, real WAV upload and prediction, waveform and spectrogram analysis, feature visualization, and downloadable project reports.

## Emotion classes

- Neutral
- Calm
- Happy
- Sad
- Angry
- Fearful
- Disgust
- Surprised

## Dataset

This project uses the official RAVDESS Speech Audio dataset:

- Official source: https://zenodo.org/records/1188976
- Download: `Audio_Speech_Actors_01-24.zip`
- 24 actors
- 1,440 speech-only WAV recordings
- Eight emotion categories

RAVDESS is an acted-emotion dataset recorded under controlled conditions. Results may not generalize to natural conversations.

The dataset must be extracted locally. Do not commit the raw dataset to this repository.

```text
data/raw/
├── Actor_01/
├── Actor_02/
...
└── Actor_24/
```

## Dataset attribution and license

The RAVDESS dataset is created and published by Livingstone and Russo. Cite the Zenodo release and the original RAVDESS publication when sharing this project or derived work. Review the dataset terms at the official Zenodo record before redistribution.

## Features

- RAVDESS filename parsing and corrupted-file validation
- Actor-independent train, validation, and test partitions
- MFCC, delta, delta-delta, mel, chroma, spectral, RMS, and zero-crossing features
- TensorFlow CNN with early stopping and checkpointing
- Genuine held-out test metrics and confusion matrix
- Real uploaded-WAV inference
- Professional multi-page Streamlit interface
- CSV, JSON, text, and image reports

## Architecture

```text
WAV -> Mono Conversion -> Resampling -> Silence Trimming ->
Amplitude Normalization -> Fixed Padding/Truncation ->
MFCC + Delta + Delta-Delta -> Conv2D CNN -> Softmax
```

## Folder structure

```text
app.py
train.py
app_pages/
src/
data/
models/
reports/
tests/
assets/
```

## Installation

Python 3.13 is the requested project runtime when TensorFlow support is available.

```powershell
py -3.13 -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Dataset setup

1. Download `Audio_Speech_Actors_01-24.zip` from the official Zenodo record.
2. Extract `Actor_01` through `Actor_24` into `data/raw`.
3. Validate the dataset:

```powershell
python -m src.data_loader --root data/raw
```

## Training and evaluation

The training pipeline uses:

- Actors 1-16 for training
- Actors 17-20 for validation
- Actors 21-24 for held-out testing
- Noise augmentation only on training recordings
- Adam optimization
- Sparse categorical cross-entropy
- Early stopping
- Best-model checkpointing
- Learning-rate reduction

Run:

```powershell
python train.py
```

The command creates:

- `models/emotion_cnn.keras`
- `models/model_metadata.json`
- `models/feature_normalizer.npz`
- `reports/actor_split_summary.json`
- `reports/dataset_summary.csv`
- `reports/training_history.csv`
- `reports/model_evaluation.json`
- `reports/classification_report.txt`
- `reports/confusion_matrix.png`
- `reports/training_curves.png`

No trained model or metrics exist until a real training run completes successfully.

## Run the application

```powershell
streamlit run app.py
```

If no model is present, the prediction studio will display an instruction to run `python train.py`.

## Testing

```powershell
python -m pytest tests -v
```

## Evaluation methodology

The test set contains actors 21-24 and is never used for training or validation. Accuracy and all class metrics are computed from real CNN predictions on that held-out set. No test values are hardcoded.

## Limitations

EmoSense AI recognizes expressed emotion in acted speech and is not a psychological or clinical diagnostic tool. It does not infer mental health, intent, or a person's actual emotional state.

## Future improvements

- Add cross-validation across larger actor partitions
- Add temporal models such as CRNN or Transformer variants
- Improve robustness to room noise and microphone variation
- Add calibrated uncertainty estimates
- Support additional validated datasets

## Acknowledgement

Project by **Nikhil Pradhan** for the **CodeAlpha Machine Learning Internship**.
