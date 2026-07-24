import argparse
import cv2
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torchvision.models.video import r3d_18

# ============================================================
# Configuration
# ============================================================

NUM_FRAMES = 16
IMAGE_SIZE = 224

CLASS_NAMES = [
    "Minor",
    "Moderate",
    "Major"
]

MODEL_PATH = "best_accident_model.pth"

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# ============================================================
# Load Model
# ============================================================

model = r3d_18(weights=None)

model.fc = nn.Linear(
    model.fc.in_features,
    3
)

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=device
    )
)

model.to(device)
model.eval()

# ============================================================
# Extract Frames
# ============================================================

def extract_frames(
    video_path,
    num_frames=NUM_FRAMES,
    image_size=IMAGE_SIZE
):

    cap = cv2.VideoCapture(video_path)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total_frames == 0:
        raise ValueError("Could not open video.")

    frame_indices = np.linspace(
        0,
        total_frames - 1,
        num_frames,
        dtype=int
    )

    frames = []

    current_frame = 0
    target_index = 0

    while cap.isOpened():

        ret, frame = cap.read()

        if not ret:
            break

        while (
            target_index < len(frame_indices)
            and current_frame == frame_indices[target_index]
        ):

            rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            resized = cv2.resize(
                rgb,
                (image_size, image_size)
            )

            resized = resized.astype(np.float32) / 255.0

            frames.append(resized)

            target_index += 1

        current_frame += 1

    cap.release()

    if len(frames) == 0:
        raise RuntimeError("No readable frames.")

    while len(frames) < num_frames:
        frames.append(frames[-1])

    frames = np.array(frames)

    tensor = np.transpose(
        frames,
        (0,3,1,2)
    )

    tensor = torch.tensor(
        tensor,
        dtype=torch.float32
    )

    return tensor

# ============================================================
# Display Sampled Frames
# ============================================================

def show_frames(
    video_path,
    num_frames=NUM_FRAMES
):

    cap = cv2.VideoCapture(video_path)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    frame_indices = np.linspace(
        0,
        total_frames-1,
        num_frames,
        dtype=int
    )

    frames = []

    current = 0
    target = 0

    while cap.isOpened():

        ret, frame = cap.read()

        if not ret:
            break

        while (
            target < len(frame_indices)
            and current == frame_indices[target]
        ):

            frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            frames.append(frame)

            target += 1

        current += 1

    cap.release()

    fig, axes = plt.subplots(
        4,
        4,
        figsize=(14,10)
    )

    for ax, frame, idx in zip(
        axes.flatten(),
        frames,
        frame_indices
    ):

        ax.imshow(frame)
        ax.set_title(f"Frame {idx}")
        ax.axis("off")

    plt.tight_layout()
    plt.show()

# ============================================================
# Predict
# ============================================================

def predict(video_path):

    video = extract_frames(video_path)

    video = video.unsqueeze(0)

    video = video.permute(
        0,
        2,
        1,
        3,
        4
    )

    with torch.no_grad():

        outputs = model(
            video.to(device)
        )

    probabilities = torch.softmax(
        outputs,
        dim=1
    )[0]

    prediction = probabilities.argmax().item()

    print("="*60)
    print("Prediction")
    print("="*60)
    print()

    print(CLASS_NAMES[prediction])
    print()

    for cls, prob in zip(
        CLASS_NAMES,
        probabilities
    ):

        print(
            f"{cls:<10}: {prob.item()*100:.2f}%"
        )

    print()

    show_frames(video_path)

# ============================================================
# Main
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "video",
        help="Path to video"
    )

    args = parser.parse_args()

    predict(args.video)
    