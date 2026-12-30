"""Decide when to answer "not sure".

A clip is accepted if its features point in nearly the same direction (cosine
similarity) as the average training clip of at least one exercise.

python unknown.py   # test the rule on the training clips only
"""
import numpy as np
from sklearn.model_selection import RepeatedStratifiedKFold

REJECT = 0.10  # accept wrongly rejecting about 1 in 10 real exercise clips


def unit(A):
    return A / np.linalg.norm(A, axis=-1, keepdims=True)


def class_centers(X, y):
    return unit(np.stack([unit(X)[y == c].mean(0) for c in np.unique(y)]))


def similarity(X, centers):
    """Similarity of each clip to its closest exercise (1 = identical direction)."""
    return (unit(np.atleast_2d(X)) @ centers.T).max(1)


def held_out_similarity(X, y):
    """Similarities of clips that were left out when the centers were computed."""
    cv = RepeatedStratifiedKFold(n_splits=7, n_repeats=5, random_state=0)
    return np.concatenate([similarity(X[te], class_centers(X[tr], y[tr])) for tr, te in cv.split(X, y)])


def fit_unknown(X, y):
    return {"centers": class_centers(X, y), "threshold": float(np.quantile(held_out_similarity(X, y), REJECT))}


def is_known(x, rule):
    return bool(similarity(x, rule["centers"])[0] >= rule["threshold"])


def main():
    from features import CLASSES, ROOT, load_split

    X, y, _ = load_split("train")
    print("Hide one exercise, build the rule from the other three, then show it the hidden one:")
    caught = 0
    for c in CLASSES:
        rule = fit_unknown(X[y != c], y[y != c])
        n = int((similarity(X[y == c], rule["centers"]) < rule["threshold"]).sum())
        caught += n
        print(f"  {c:13} {n}/{(y == c).sum()} flagged as not sure")
    print(f"  total         {caught}/{len(y)} = {caught / len(y):.0%}")
    static = np.load(ROOT / "baseline_static.npz")["X"]
    rule = fit_unknown(X, y)
    n = int((similarity(static, rule["centers"]) < rule["threshold"]).sum())
    print(f"Frozen, motionless clips: {n}/{len(static)} flagged as not sure")
    print(f"Threshold: {rule['threshold']:.3f}")


if __name__ == "__main__":
    main()
