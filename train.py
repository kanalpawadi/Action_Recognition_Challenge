"""Cross-validate on the training clips, then fit and save the classifier.
This script never touches the test clips."""
import joblib
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import CLASSES, MODEL_FILE, load_split
from unknown import fit_unknown


def make(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))


def main():
    X, y, names = load_split("train")
    print(f"{len(y)} training clips, {X.shape[1]} features each")

    # Each fold holds out one clip per class; repeated to average out lucky splits.
    cv = RepeatedStratifiedKFold(n_splits=7, n_repeats=5, random_state=0)
    print(f"guessing: {cross_val_score(DummyClassifier(), X, y, cv=cv).mean():.1%}")
    scores = {}
    for C in (0.001, 0.01, 0.1, 1.0):
        scores[C] = cross_val_score(make(C), X, y, cv=cv).mean()
        print(f"C={C:<6} cross-validated accuracy {scores[C]:.1%}")
    best = max(scores, key=lambda C: (round(scores[C], 6), -C))  # tie: stronger regularization
    print("chosen C =", best)

    pred = cross_val_predict(make(best), X, y, cv=StratifiedKFold(7, shuffle=True, random_state=0))
    print("cross-validation confusion (rows = true, columns = predicted):", CLASSES)
    print(confusion_matrix(y, pred, labels=CLASSES))
    for n, t, p in zip(names, y, pred):
        if t != p:
            print(f"  wrong: {n}  {t} -> {p}")

    rule = fit_unknown(X, y)
    print(f"not-sure threshold: similarity below {rule['threshold']:.3f}")
    joblib.dump({"clf": make(best).fit(X, y), "unknown": rule}, MODEL_FILE)
    print("saved", MODEL_FILE.name)


if __name__ == "__main__":
    main()
