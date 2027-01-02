"""Error analysis of the proposed detector -> results/errors.json"""
import glob, json, pickle, re, sys, numpy as np; from common import *; from collections import Counter
code, y = load_labeled(); y = np.array(y); n = np.array([len(lex(c)) for c in code]); O = {}; PR = pickle.load(open("data/prune.pkl", "rb")); pn = np.array([len(lex(PR["src"]["L", i])) for i in range(len(y))])
L = lambda m: [np.load(f) for f in sorted(glob.glob(f"results/oof/disjoint_[0-9]_{m}.npy"))]
for m in ("abl-cnn4k", "abl-pcnn4k", "gnn-sup", "abl-pgnn", "abl-hyb4k", "abl-phyb4k"): print(m, "acc >4096:", round(100 * np.mean([(P.argmax(1) == y)[n > 4096].mean() for P in L(m)]), 1), "<=4096:", round(100 * np.mean([(P.argmax(1) == y)[n <= 4096].mean() for P in L(m)]), 1))
print("pruned text still >4096:", (pn > 4096).sum(), "of", (n > 4096).sum())
A = np.array([P.argmax(1) for P in L("abl-phyb4k")]); w = (A != y).all(0); T = [set(lex(c)) for c in code]
for i in np.where(w)[0]: print(i, CLASSES[y[i]], "->", [CLASSES[a] for a in A[:, i]], "tok", n[i], {k: k in T[i] for k in ("call", "send", "transfer", "delegatecall", "callcode", "now", "timestamp")})
q = np.load("data/cgt/meta.npz"); Y = q["Y"][:, 0]; src = [None] * len(Y)
import zipfile, os; ids = list(map(str, q["ids"])); S = PR["src"]; C = [S["C", k] for k in ids]; H = [np.load(f) for f in sorted(glob.glob("results/oof/full_native_[0-9].npz"))]; cv = np.array([bool(re.search(r"\.call\s*(\.\s*(value|gas)|\{|\()", c)) for c in C]); val = np.array([bool(re.search(r"\.call\s*(\.\s*gas\s*\([^)]*\)\s*)?(\.\s*value|\{[^}]*value)", c)) for c in C]); ln = np.array([len(lex(c)) for c in C])
Z = np.array([h["th_phyb4k"][:, 0] for h in H]); fn, fp = (Y == 1) & ~Z, (Y == 0) & Z; print("seeds", len(H), "FN", fn.sum(1), "FP", fp.sum(1)); af, ap = fn.all(0), fp.all(0)
s = lambda m: dict(n=int(m.sum()), call=float(cv[m].mean().round(3)), call_value=float(val[m].mean().round(3)), long=float((ln[m] > 4096).mean().round(3)), median_tokens=float(np.median(ln[m]))) if m.any() else {}
for k, m in (("positives", Y == 1), ("negatives", Y == 0), ("always missed", af), ("never missed", (Y == 1) & Z.all(0)), ("always false alarm", ap)): print(k, s(m))
neg = (Y == 0) & val; print("negatives with call.value", neg.sum(), "flagged share", [float(z[neg].mean().round(3)) for z in Z], "negatives without call.value flagged", [float(z[(Y == 0) & ~val].mean().round(4)) for z in Z], "recall with value", [float(z[(Y == 1) & val].mean().round(3)) for z in Z], "recall without", [float(z[(Y == 1) & ~val].mean().round(3)) for z in Z], (Y==1).sum(), ((Y==1)&val).sum())
