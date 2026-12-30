"""Turn a video into 512 numbers using a frozen, pretrained R(2+1)D-18."""
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.models.video import R2Plus1D_18_Weights, r2plus1d_18

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "action-recognition-challenge-main" / "dataset"
MODEL_FILE = ROOT / "classifier.joblib"
CLASSES = ["jump_rope", "jumping_jack", "lunge", "squat"]

FRAMES = 16         # frames the network sees at once
SAMPLE_FPS = 12.5   # every 2nd frame of a 25 fps clip, so 16 frames cover ~1.3 s
WINDOWS = 5         # overlapping windows spread evenly over the video

WEIGHTS = R2Plus1D_18_Weights.KINETICS400_V1


def load_backbone():
    model = r2plus1d_18(weights=WEIGHTS)
    model.fc = torch.nn.Identity()  # drop the 400-action layer, keep the 512 features
    return model.eval()


def read_frames(path):
    """Read a video as RGB frames at about SAMPLE_FPS."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not 1 <= fps <= 240:  # missing or nonsense metadata
        fps = 25.0
    step = max(fps / SAMPLE_FPS, 1.0)
    frames, i, wanted = [], 0, 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i >= wanted:
            frame = cv2.resize(frame, (171, 128), interpolation=cv2.INTER_AREA)
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            wanted += step
        i += 1
    cap.release()
    if not frames:
        raise ValueError(f"Could not read any frames from {path}")
    while len(frames) < FRAMES:  # very short video: hold the last frame
        frames.append(frames[-1])
    return np.stack(frames)


@torch.inference_mode()
def extract(path, backbone):
    """Average the features of several windows into one 512-number vector."""
    frames = torch.from_numpy(read_frames(path)).permute(0, 3, 1, 2)
    starts = np.linspace(0, len(frames) - FRAMES, WINDOWS).round().astype(int)
    prep = WEIGHTS.transforms()  # the same preprocessing used in pretraining
    batch = torch.stack([prep(frames[s:s + FRAMES]) for s in sorted(set(starts))])
    return backbone(batch).mean(0).numpy()


def load_split(split):
    """Return features, labels and file names for 'train' or 'test' (cached)."""
    cache = ROOT / f"features_{split}.npz"
    if cache.exists():
        d = np.load(cache)
        return d["X"], d["y"], d["names"]
    backbone = load_backbone()
    files = [(p, c) for c in CLASSES for p in sorted((DATA / c / split).glob("*.mp4"))]
    X = np.stack([extract(p, backbone) for p, _ in files])
    y = np.array([c for _, c in files])
    names = np.array([p.name for p, _ in files])
    np.savez(cache, X=X, y=y, names=names)
    return X, y, names
