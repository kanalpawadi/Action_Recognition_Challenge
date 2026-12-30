"""Score the saved classifier on the 12 test clips. Run after train.py."""
import joblib
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix

from features import CLASSES, MODEL_FILE, load_split
from unknown import is_known

X, y, names = load_split("test")
saved = joblib.load(MODEL_FILE)
clf = saved["clf"]
sure = [is_known(x, saved["unknown"]) for x in X]
prob = clf.predict_proba(X)
pred = clf.classes_[prob.argmax(1)]
for n, t, p, q, s in zip(names, y, pred, prob.max(1), sure):
    print(f"{'ok   ' if t == p else 'WRONG'} {n:34} true={t:13} predicted={p:13} {q:.0%}{'' if s else '  NOT SURE'}")
right = int((pred == y).sum())
ci = binomtest(right, len(y)).proportion_ci()
print(f"\ntest accuracy {right}/{len(y)} = {right / len(y):.1%}, 95% interval {ci.low:.0%} to {ci.high:.0%}")
print(f"accepted as a known exercise: {sum(sure)}/{len(y)}")
print("confusion (rows = true, columns = predicted):", CLASSES)
print(confusion_matrix(y, pred, labels=CLASSES))
