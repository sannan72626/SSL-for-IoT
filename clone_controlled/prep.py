"""Builds data/labeled.pkl, data/unlabeled.pkl and results/dataset_audit.json."""
import zipfile, json, pickle, os, sys, time
from collections import Counter
from multiprocessing import Pool
import numpy as np, scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from common import *
Z = "data/smartbugs-wild.zip"
def work(names):
    z = zipfile.ZipFile(Z); cw, cl, out = Counter(), Counter(), []
    for n in names:
        c = z.read(n).decode("utf-8", "ignore"); w, l = ws(c), lex(c)
        cw.update(w); cl.update(l); out.append((w[:MAXLEN], l[:MAXLEN], sha(l), sha(abstract(l))))
    return cw, cl, out
def main():
    t = time.time(); os.makedirs("results", exist_ok=True)
    code, y = load_labeled(); y = np.array(y)
    L = [lex(c) for c in code]; W = [ws(c) for c in code]; A = [abstract(l) for l in L]
    vocab, r, c = {}, [], []
    for i, a in enumerate(A):
        for s in {tuple(a[j:j+5]) for j in range(max(1, len(a)-4))}:
            r.append(i); c.append(vocab.setdefault(s, len(vocab)))
    X = sp.csr_matrix((np.ones(len(r), np.float32), (r, c)), shape=(len(A), len(vocab)))
    I = (X @ X.T).toarray(); n = np.diag(I); J = I / np.maximum(n[:, None] + n[None] - I, 1)
    names = sorted(x for x in zipfile.ZipFile(Z).namelist() if x.endswith(".sol"))
    with Pool(6) as p: parts = p.map(work, [names[k::24] for k in range(24)])
    cw, cl, U = Counter(), Counter(), []
    for a, b, o in parts: cw += a; cl += b; U += o
    un, ua = {u[2] for u in U}, {u[3] for u in U}
    hn, ha = [sha(l) for l in L], [sha(a) for a in A]
    aud = dict(labeled=len(y), class_counts={k: int((y == i).sum()) for i, k in enumerate(CLASSES)},
        exact_unique=len(set(code)), normalized_unique=len(set(hn)), identifier_abstracted_unique=len(set(ha)),
        truncated_at_512_ws=float(np.mean([len(w) > 512 for w in W])), truncated_at_512_lex=float(np.mean([len(l) > 512 for l in L])),
        unlabeled=len(U), unlabeled_normalized_unique=len(un), unlabeled_abstracted_unique=len(ua),
        labeled_in_unlabeled_normalized=int(sum(h in un for h in hn)), labeled_in_unlabeled_abstracted=int(sum(h in ua for h in ha)))
    groups = {}
    for th in (0.7, 0.8, 0.9):
        k, g = connected_components(sp.csr_matrix(J >= th)); groups[th] = g
        mixed = [q for q in range(k) if len(set(y[g == q])) > 1]
        aud[f"clusters_J{th}"] = dict(n=int(k), largest=int(np.bincount(g).max()), mixed_label_clusters=len(mixed),
            rows_in_mixed=int(np.isin(g, mixed).sum()), per_class={c: len(set(g[y == i])) for i, c in enumerate(CLASSES)})
    # leakage in the original split (same calls and seed as the published repository)
    from sklearn.model_selection import train_test_split
    ix = np.arange(len(y)); tr, te = train_test_split(ix, test_size=.2, random_state=42, stratify=y)
    va, te = train_test_split(te, test_size=.5, random_state=42, stratify=y[te])
    m = J[np.ix_(te, tr)].max(1); H = set(hn[i] for i in tr); HA = set(ha[i] for i in tr)
    aud["original_split"] = dict(sizes=[len(tr), len(va), len(te)], test_support={c: int((y[te] == i).sum()) for i, c in enumerate(CLASSES)},
        test_normalized_copy_in_train=float(np.mean([hn[i] in H for i in te])), test_abstracted_copy_in_train=float(np.mean([ha[i] in HA for i in te])),
        **{f"test_J>={th}_in_train": float(np.mean(m >= th)) for th in (.7, .8, .9)})
    json.dump(aud, open("results/dataset_audit.json", "w"), indent=1)
    pickle.dump(dict(y=y, W=W, L=L, ha=ha, groups=groups, split=(tr, va, te)), open("data/labeled.pkl", "wb"))
    pickle.dump(dict(cw=cw.most_common(60000), cl=cl.most_common(60000), U=U), open("data/unlabeled.pkl", "wb"))
    print(json.dumps(aud, indent=1)); print("sec", time.time() - t)
if __name__ == "__main__": main()
