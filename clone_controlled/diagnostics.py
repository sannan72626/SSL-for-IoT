"""Extra analyses of saved predictions: per-class precision/recall, confusion, calibration, compiler-version shortcut. -> results/diagnostics.json"""
import json, re, numpy as np, collections
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support as prf, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from common import *; from common import _C1, _C2
from scipy.optimize import minimize_scalar
code, y = load_labeled(); y = np.array(y); g = np.load("data/meta.npz")["g8"]; O = {}
L = lambda s, m: np.load(f"results/oof/disjoint_{s}_{m}.npy").astype(float)
def ece(P, y, b=15):
    c, a = P.max(1), P.argmax(1) == y; e = np.linspace(0, 1, b + 1); q = np.clip(np.digitize(c, e[1:-1]), 0, b - 1); return float(sum((q == i).mean() * abs(c[q == i].mean() - a[q == i].mean()) for i in range(b) if (q == i).any()))
def temp(P, y): l = np.log(np.clip(P, 1e-7, 1)); f = lambda t: -np.log(np.clip((lambda e: e / e.sum(1, keepdims=True))(np.exp(l / t))[np.arange(len(y)), y], 1e-12, 1)).mean(); return minimize_scalar(f, bounds=(.2, 10), method="bounded").x
for m in ("cnn-sup", "gnn-sup", "hyb-sup", "abl-cnn4k", "abl-hyb4k", "abl-phyb4k"):
    if not __import__("os").path.exists(f"results/oof/disjoint_2_{m}.npy"): print("missing", m); continue
    r = []
    for s in range(3):
        P = L(s, m); f = np.load(f"results/oof/disjoint_{s}_fold.npy"); p, rc, f1, _ = prf(y, P.argmax(1), labels=range(4), zero_division=0); Q = P.copy()
        for k in range(5):                     # temperature fitted on the other folds' out-of-fold predictions, applied to fold k
            t = temp(P[f != k], y[f != k]); e = np.exp(np.log(np.clip(P[f == k], 1e-7, 1)) / t); Q[f == k] = e / e.sum(1, keepdims=True)
        r.append(dict(precision=p, recall=rc, conf=confusion_matrix(y, P.argmax(1)), ece=ece(P, y), ece_ts=ece(Q, y), acc=(P.argmax(1) == y).mean(), mean_conf=P.max(1).mean()))
    O[m] = {k: np.mean([x[k] for x in r], 0).round(4).tolist() for k in r[0]}
ver = [(lambda q: "0." + q.group(1) if q else "none")(re.search(r"pragma\s+solidity[^;]*?0\.(\d+)", _C2.sub(" ", _C1.sub(" ", c)))) for c in code]; O["version_by_class"] = {c: dict(collections.Counter(v for v, l in zip(ver, y) if l == k).most_common()) for k, c in enumerate(CLASSES)}
full = [(lambda q: q.group(1).strip() if q else "none")(re.search(r"pragma\s+solidity\s*([^;]+);", _C2.sub(" ", _C1.sub(" ", c)))) for c in code]; res = []
for s in range(3):                             # classifier that sees only the pragma string
    pr = np.zeros(len(y), int)
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=s).split(y, y, g):
        w = 1 / np.bincount(y[tr], minlength=4); T = collections.defaultdict(lambda: np.zeros(4)); [T[full[i]].__setitem__(y[i], T[full[i]][y[i]] + w[y[i]]) for i in tr]; pr[te] = [T[full[i]].argmax() if full[i] in T else 0 for i in te]
    res.append(f1_score(y, pr, average="macro"))
O["pragma_only_macroF1"] = [float(np.mean(res)), float(np.std(res))]
safe = np.array([bool(re.search(r"\blibrary\s+SafeMath|using\s+SafeMath", c)) for c in code]); O["safemath_share"] = {c: float(safe[y == k].mean()) for k, c in enumerate(CLASSES)}
json.dump(O, open("results/diagnostics.json", "w"), indent=1); print(json.dumps(O))
