"""Does motion help? Compare feature types on the TRAINING clips only.

python baseline.py resnet   # extract ResNet-18 features (single frame, and 5 frames averaged)
python baseline.py static   # extract R(2+1)D features with motion removed
python baseline.py          # compare everything with the same cross-validation
"""
import sys

import numpy as np
import torch
from sklearn.model_selection import RepeatedStratifiedKFold
from torchvision.models import ResNet18_Weights, resnet18

from features import CLASSES, DATA, FRAMES, ROOT, WEIGHTS, WINDOWS, load_backbone, load_split, read_frames
from train import make

FILES = [p for c in CLASSES for p in sorted((DATA / c / "train").glob("*.mp4"))]


def window_starts(frames):
    return np.linspace(0, len(frames) - FRAMES, WINDOWS).round().astype(int)


@torch.inference_mode()
def extract_resnet():
    net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    net.fc = torch.nn.Identity()
    net.eval()
    w = WEIGHTS.transforms()  # same resize and crop as the video model
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    one, five = [], []
    for p in FILES:
        f = torch.from_numpy(read_frames(p)).permute(0, 3, 1, 2)
        pick = [len(f) // 2] + [s + FRAMES // 2 for s in window_starts(f)]
        x = f[pick].float() / 255
        top, left = (x.shape[2] - 112) // 2, (x.shape[3] - 112) // 2
        x = x[:, :, top:top + 112, left:left + 112]
        x = torch.nn.functional.interpolate(x, size=(224, 224), mode="bilinear")  # ResNet's usual size
        out = net((x - mean) / std).numpy()
        one.append(out[0])
        five.append(out[1:].mean(0))
    np.savez(ROOT / "baseline_resnet.npz", one=one, five=five)


@torch.inference_mode()
def extract_static():
    net, prep, rows = load_backbone(), WEIGHTS.transforms(), []
    for p in FILES:
        f = torch.from_numpy(read_frames(p)).permute(0, 3, 1, 2)
        clips = [prep(f[s + FRAMES // 2].repeat(FRAMES, 1, 1, 1)) for s in window_starts(f)]
        rows.append(net(torch.stack(clips)).mean(0).numpy())
    np.savez(ROOT / "baseline_static.npz", X=rows)


def compare():
    X, y, names = load_split("train")
    assert list(names) == [p.name for p in FILES]
    r = np.load(ROOT / "baseline_resnet.npz")
    sets = {
        "ResNet-18, 1 frame": r["one"],
        "ResNet-18, 5 frames averaged": r["five"],
        "R(2+1)D, motion removed": np.load(ROOT / "baseline_static.npz")["X"],
        "R(2+1)D, real video": X,
    }
    splits = list(RepeatedStratifiedKFold(n_splits=7, n_repeats=5, random_state=0).split(X, y))
    grid = (0.001, 0.01, 0.1, 1.0)
    print("accuracy at C =", grid)
    for name, F in sets.items():
        hit = {C: np.zeros(len(y)) for C in grid}  # how often each clip is right, out of 5
        guess = {C: [] for C in grid}
        for C in grid:
            for tr, te in splits:
                p = make(C).fit(F[tr], y[tr]).predict(F[te])
                hit[C][te] += p == y[te]
                guess[C] += list(zip(y[te], p))
        acc = {C: hit[C].mean() / 5 for C in grid}
        best = max(grid, key=lambda C: (round(acc[C], 6), -C))
        per = {c: f"{hit[best][y == c].mean() / 5:.0%}" for c in CLASSES}
        print(f"{name:30}", " ".join(f"{acc[C]:6.1%}" for C in grid), f"| best {acc[best]:.1%}", per)
        wrong = [g for g in guess[best] if g[0] != g[1]]
        top = sorted({w: wrong.count(w) for w in wrong}.items(), key=lambda t: -t[1])[:3]
        print("    most common mistakes (of 140 predictions):", "; ".join(f"{a}->{b} x{n}" for (a, b), n in top))


if __name__ == "__main__":
    {"resnet": extract_resnet, "static": extract_static}.get(sys.argv[1] if len(sys.argv) > 1 else "", compare)()
