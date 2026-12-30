"""Max Jaccard (5-gram, identifier-abstracted) of each unlabeled contract to any labeled one -> data/overlap.npz"""
import zipfile, zlib, pickle, time, json
from multiprocessing import Pool
import numpy as np, scipy.sparse as sp
from common import *
Z = "data/smartbugs-wild.zip"
def sh(code):
    a = abstract(lex(code)); return np.array(sorted({zlib.crc32(" ".join(a[j:j+5]).encode()) for j in range(max(1, len(a)-4))}), dtype=np.int64)
_G = {}
def init(vocab): _G["v"] = vocab
def work(names):
    z = zipfile.ZipFile(Z); v = _G["v"]; out = []
    for n in names:
        s = sh(z.read(n).decode("utf-8", "ignore")); p = np.searchsorted(v, s); p[p == len(v)] = 0
        out.append((len(s), p[v[p] == s].astype(np.int32)))
    return out
if __name__ == "__main__":
    t = time.time(); code, y = load_labeled(); S = [sh(c) for c in code]; v = np.unique(np.concatenate(S))
    mk = lambda R: sp.csr_matrix((np.ones(sum(map(len, R)), np.float32), np.concatenate(R), np.cumsum([0]+[len(r) for r in R])), shape=(len(R), len(v)))
    A = mk([np.searchsorted(v, s) for s in S]); na = np.array([len(s) for s in S])
    names = sorted(x for x in zipfile.ZipFile(Z).namelist() if x.endswith(".sol"))
    with Pool(6, init, (v,)) as p: parts = p.map(work, [names[k::24] for k in range(24)])   # same order as prep.py
    U = [o for q in parts for o in q]; nu = np.array([u[0] for u in U]); B = mk([u[1] for u in U])
    best, arg = np.zeros(len(U), np.float32), np.zeros(len(U), np.int32); lb = np.zeros(len(S), np.float32)
    for i in range(0, len(U), 2000):
        I = (B[i:i+2000] @ A.T).toarray(); J = I / np.maximum(nu[i:i+2000, None] + na[None] - I, 1)
        best[i:i+2000] = J.max(1); arg[i:i+2000] = J.argmax(1); lb = np.maximum(lb, J.max(0))
    np.savez("data/overlap.npz", best=best, arg=arg)
    r = {"unlabeled_J>=0.8_to_labeled": int((best >= .8).sum()), "labeled_J>=0.8_to_unlabeled": int((lb >= .8).sum()), "clean_pool": int((best < .8).sum())}
    a = json.load(open("results/dataset_audit.json")); a["cross_corpus"] = r; json.dump(a, open("results/dataset_audit.json", "w"), indent=1); print(r, time.time() - t)
