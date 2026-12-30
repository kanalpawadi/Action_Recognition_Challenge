"""Predict the exercise in one video:  python predict.py path/to/video.mp4"""
import sys

import joblib

from features import MODEL_FILE, extract, load_backbone
from unknown import is_known

if len(sys.argv) != 2:
    sys.exit("Usage: python predict.py path/to/video.mp4")
saved = joblib.load(MODEL_FILE)
clf = saved["clf"]
try:
    x = extract(sys.argv[1], load_backbone())
except ValueError as e:
    sys.exit(str(e))
prob = clf.predict_proba([x])[0]
best = clf.classes_[prob.argmax()]
print("Prediction:", best if is_known(x, saved["unknown"]) else f"not sure (closest match: {best})")
for p, c in sorted(zip(prob, clf.classes_), reverse=True):
    print(f"  {c:13} {p:.1%}")
