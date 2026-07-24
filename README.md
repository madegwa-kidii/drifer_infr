# Drifer Accident Severity Classification

A deep learning project for classifying the severity of road traffic accidents from video footage using a 3D Convolutional Neural Network (R3D-18).

This repository is the first stage of the **Drifer** intelligent accident response system. Given a short accident video, the model predicts whether the accident is:

- 🟢 Minor
- 🟡 Moderate
- 🔴 Major

The long-term goal is to deploy this model on a Raspberry Pi equipped with a Hailo AI accelerator for real-time accident analysis and automated emergency response.

---

## Features

- Video-based accident severity classification
- 3D ResNet-18 (R3D-18) architecture
- Automatic extraction of 16 evenly spaced frames
- Displays prediction confidence for each class
- Visualizes the sampled frames used for inference
- Runs on both CPU and CUDA-enabled GPUs

---

## Repository Structure

```
.
├── 01_Accident_Severity_Training.ipynb   # Model training notebook
├── best_accident_model.pth               # Trained model weights
├── predict.py                            # Inference script
├── crash.mp4                             # Sample accident video
├── take.mp4                              # Sample video
├── requirements.txt
└── README.md
```

---

## Dataset

Training was performed using the **Real-World Vehicle Crash Dataset (Balanced)**.

Dataset statistics:

- 1,500 real-world accident videos
- Balanced classes
    - Minor (500)
    - Moderate (500)
    - Major (500)
- Standard train / validation / test split
- Average video duration: ~20 seconds

Each video is represented using 16 uniformly sampled frames.

---

## Model Architecture

The classifier is based on **TorchVision's R3D-18** video classification network.

```
Video
      ↓
Extract 16 Frames
      ↓
Resize (224 × 224)
      ↓
Normalize
      ↓
R3D-18
      ↓
Fully Connected Layer
      ↓
Minor / Moderate / Major
```

The original ImageNet/Kinetics classification head was replaced with a custom 3-class output layer.

---

## Installation

Clone the repository:

```bash
git clone https://github.com/<your-username>/drifer_infer.git

cd drifer_infer
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it.

Linux/macOS

```bash
source .venv/bin/activate
```

Windows

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Running Inference

Predict the severity of a video:

```bash
python predict.py crash.mp4
```

or

```bash
python predict.py path/to/video.mp4
```

Example output:

```
============================================================
Prediction
============================================================

Major

Minor     : 1.32%
Moderate  : 4.17%
Major     : 94.51%
```

After prediction, the script also displays the 16 sampled frames used by the model.

---

## Training

Model training is documented in

```
01_Accident_Severity_Training.ipynb
```

The notebook includes:

- Dataset preparation
- Video preprocessing
- Frame extraction
- Training
- Validation
- Model checkpointing
- Inference testing

---

## Current Performance

Current validation accuracy:

```
62.67%
```

This serves as the baseline model and demonstrates that video-based accident severity classification is feasible, while leaving room for further improvement.

---

## Limitations

Current limitations include:

- Only 16 sampled frames per video
- No temporal attention mechanism
- No object tracking
- No sensor fusion
- No real-time inference pipeline
- Trained only on three severity classes

---

## Future Work

This repository represents the first AI component of the larger Drifer system.

Planned improvements include:

- Confusion matrix and detailed evaluation
- Hyperparameter optimization
- Video Transformers (VideoMAE / Swin Transformer)
- SlowFast or X3D architectures
- Real-time inference
- Hailo AI accelerator deployment
- Raspberry Pi optimization
- Rolling video buffer
- Automatic crash detection
- Emergency alert system
- GPS integration
- Live dashboard

---

## Long-Term System Architecture

```
Camera
      │
      ▼
Continuous Video Stream
      │
      ▼
Crash Detection
      │
      ▼
30-second Video Buffer
      │
      ▼
Accident Severity Classification
      │
      ▼
Decision Engine
      ├── Store Evidence
      ├── Upload Clip
      ├── Send GPS
      └── Emergency Notification
```

---

## Technologies Used

- Python
- PyTorch
- TorchVision
- OpenCV
- NumPy
- Matplotlib

---

## License

This project is intended for research and educational purposes.

Please respect the license of the dataset used during training.

---

## Acknowledgements

- PyTorch
- TorchVision
- OpenCV
- Kaggle
- Real-World Vehicle Crash Dataset (Balanced)