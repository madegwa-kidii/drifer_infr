"""
Ring-buffer camera capture with manual (Tab-key) trigger.

Continuously holds the last `BUFFER_SECONDS` of video in memory.
When the trigger fires (Tab key, later: accelerometer/impact signal),
the current buffer contents are written out to an .mp4 file.

Later, replace `check_trigger()` with your real trigger source
(e.g. accelerometer spike, GPIO interrupt, IMU threshold) and swap
`save_clip()`'s target from disk to your R3D-18 preprocessing step.
"""

import cv2
import time
import os
from collections import deque
from datetime import datetime

# ---- Config ----
CAMERA_INDEX = 0
FPS = 20                    # target capture rate
BUFFER_SECONDS = 30
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
OUTPUT_DIR = "clips"
TRIGGER_KEY = ord(" ")      # spacebar (Tab gets eaten by some window managers)

BUFFER_LEN = FPS * BUFFER_SECONDS


def save_clip(frames, fps):
    """Write buffered frames to an mp4 file."""
    if not frames:
        print("Buffer empty, nothing to save.")
        return

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    filename = os.path.join(
        OUTPUT_DIR, f"clip_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
    )

    height, width = frames[0].shape[:2]

    # avc1 = H.264, which VS Code / browsers / most players handle natively.
    # mp4v (MPEG-4 Part 2) is also valid but many web-based video players
    # (like VS Code's preview) refuse to play it.
    fourcc = cv2.VideoWriter_fourcc(*"avc1")
    writer = cv2.VideoWriter(filename, fourcc, fps, (width, height))

    if not writer.isOpened():
        print("H.264 (avc1) encoder unavailable on this system, "
              "falling back to mp4v (may not preview in VS Code, "
              "but will play in VLC/mpv/ffplay).")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(filename, fourcc, fps, (width, height))

    for frame in frames:
        writer.write(frame)
    writer.release()

    print(f"Saved {len(frames)} frames ({len(frames)/fps:.1f}s) -> {filename}")


def main():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, FPS)

    if not cap.isOpened():
        raise RuntimeError("Could not open camera.")

    buffer = deque(maxlen=BUFFER_LEN)

    print("Recording to ring buffer. Press SPACE to save last "
          f"{BUFFER_SECONDS}s clip. Press 'q' to quit.")
    print("(Click the video window first so it has keyboard focus.)")

    target_dt = 1.0 / FPS
    last_time = time.time()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Frame grab failed, stopping.")
                break

            buffer.append(frame.copy())

            cv2.imshow("Ring Buffer Feed (Tab=save, q=quit)", frame)
            key = cv2.waitKey(1) & 0xFF

            if key != 255:  # 255 = no key pressed; anything else, show it
                print(f"[debug] key pressed: {key}")

            if key == TRIGGER_KEY:
                # Snapshot the buffer immediately so it isn't mutated
                # while we're writing it out.
                snapshot = list(buffer)
                save_clip(snapshot, FPS)

            elif key == ord("q"):
                break

            # naive pacing so capture stays close to FPS
            elapsed = time.time() - last_time
            sleep_time = target_dt - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)
            last_time = time.time()

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()