"""usage: train.py random|randomclean|disjoint partition_seed cfg1,cfg2,...   cfg = lr | {cnn,gnn,hyb}:{sup,pl,mt,mt+pl}
random   = protocol of the rejected paper (stratified folds, whitespace tokens incl. comments, vocabulary from train+SmartBugs, full pool)
disjoint = clone clusters (J>=0.8) never cross folds, code-only tokens, train-only vocabulary, pool purged of near-clones of labeled data
Writes out-of-fold probabilities to results/oof/<protocol>_<seed>_<cfg>.npy (N x 4) and fold ids."""
import sys, os, time, copy, pickle, warnings; warnings.filterwarnings("ignore")
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch_geometric.nn import GraphConv, global_mean_pool, global_max_pool
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import f1_score
from common import MAXLEN, VOCAB
D = "cuda"; proto, pseed, todo = sys.argv[1], int(sys.argv[2]), sys.argv[3].split(","); dis = proto == "disjoint"; clean = proto != "random"   # "randomclean" = random split with the clean tokeniser/vocabulary (isolates the split effect)
M = np.load("data/meta.npz"); y, g = M["y"], M["g8"]; Z = np.load(f"data/enc_{'lex' if clean else 'ws'}.npz"); L, uc, full, off = (Z[k] for k in ("L", "uc", "full", "off"))
class Graphs:                                            # CFGs packed on the GPU; contracts that did not compile get one zero node
    def __init__(s, recs, d):
        X, E, n, e = [], [], [], []
        for r in recs:
            ok = r is not None and "err" not in r and len(r["X"]); x = r["X"] if ok else np.zeros((1, d), np.uint8); q = r["E"] if ok else np.zeros((0, 2), np.int32)
            X.append(x); E.append(q); n.append(len(x)); e.append(len(q))
        s.X = torch.tensor(np.concatenate(X), device=D); s.E = torch.tensor(np.concatenate(E), device=D).long(); s.n, s.e = (torch.tensor(v, device=D) for v in (n, e)); s.no, s.eo = s.n.cumsum(0) - s.n, s.e.cumsum(0) - s.e
    def batch(s, b):
        def rng(o, c): r = torch.repeat_interleave(torch.arange(len(b), device=D), c); st = c.cumsum(0) - c; return r, o[r] + torch.arange(len(r), device=D) - st[r]
        n, e = s.n[b], s.e[b]; gi, ni = rng(s.no[b], n); ei, ej = rng(s.eo[b], e); st = n.cumsum(0) - n
        return s.X[ni].float(), (s.E[ej] + st[ei][:, None]).t(), gi, len(b)
DIM = None; GL = GU = None; GUid = None
if any(c[:3] in ("gnn", "hyb") for c in todo):
    cl = pickle.load(open("data/cfg_labeled.pkl", "rb")); DIM = next(len(r["X"][0]) for r in cl.values() if "err" not in r and len(r["X"])); GL = Graphs([cl.get(i) for i in range(len(y))], DIM)
    if any(c[:3] in ("gnn", "hyb") and not c.endswith("sup") for c in todo):
        cu = pickle.load(open("data/cfg_unlabeled.pkl", "rb")); GUid = np.array([i for i in sorted(cu) if "err" not in cu[i] and len(cu[i]["X"])]); GU = Graphs([cu[i] for i in GUid], DIM); del cu
UA = None
if any(c != "lr" and not c.endswith("sup") for c in todo): UA = Z["U"]
class Net(nn.Module):
    def __init__(s, kind, d=128):
        super().__init__(); s.k = kind; w = 0
        if kind != "gnn": s.e = nn.Embedding(VOCAB + 1, d, padding_idx=0); s.c = nn.ModuleList(nn.Conv1d(d, 128, k) for k in (3, 4, 5)); w += 384   # published CNN
        if kind != "cnn": s.i = nn.Linear(DIM, 64); s.g = nn.ModuleList(GraphConv(64, 64) for _ in range(3)); w += 128                               # Eq. (gnn_update)
        s.f = nn.Linear(w, 256); s.o = nn.Linear(256, 4); s.dr = nn.Dropout(.5)
    def forward(s, x, gr, aug=False):
        h = []
        if s.k != "gnn":
            if aug: x = torch.where((torch.rand(x.shape, device=D) < .1) & (x > 0), 1, x)
            z = s.e(x).transpose(1, 2); h += [F.relu(c(z)).amax(2) for c in s.c]
        if s.k != "cnn":
            X, E, b, n = gr
            if aug: X = X * (torch.rand(len(X), 1, device=D) >= .1)
            v = F.relu(s.i(X))
            for c in s.g: v = v + F.relu(c(v, E))
            h += [global_mean_pool(v, b, n), global_max_pool(v, b, n)]
        return s.o(s.dr(F.relu(s.f(torch.cat(h, 1)))))
def take(X, G, b, kind): return (None if kind == "gnn" else X[b].long()), (None if kind == "cnn" else G.batch(b))
def prob(m, X, G, ids):
    m.eval()
    with torch.no_grad(): return torch.cat([m(*take(X, G, ids[i:i+256], m.k)).float().softmax(1) for i in range(0, len(ids), 256)]).cpu().numpy()
def fit(kind, mode, X, G, tr, va, U, GUu, seed, ep=15, lr=1e-3):
    torch.manual_seed(seed); m = Net(kind).to(D); te = copy.deepcopy(m); [p.requires_grad_(False) for p in te.parameters()]
    Y = torch.tensor(y, device=D); opt = torch.optim.Adam(m.parameters(), lr, fused=True); best = (-1, None); step = 0; tot = ep * (len(tr) // 32)
    cw = torch.tensor([.90, .80, .90, .90], device=D); nU = 0 if mode == "sup" else (len(U) if kind == "cnn" else len(GUu.n))   # class thresholds fixed a priori
    for e in range(ep):
        m.train(); te.eval(); pm = tr[torch.randperm(len(tr), device=D)]
        for i in range(0, len(tr) - 31, 32):
            b = pm[i:i+32]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = F.cross_entropy(m(*take(X, G, b, kind)), Y[b])
                if mode != "sup":
                    u = take(U, GUu, torch.randint(nU, (96,), device=D), kind); lo = m(*u, aug=True).float()
                    with torch.no_grad(): q = te(*u).float().softmax(1)
                    r = min(1., step / (.3 * tot))
                    if "mt" in mode: loss = loss + 5 * r * F.mse_loss(lo.softmax(1), q)
                    if "pl" in mode: c, k = q.max(1); w = (c >= cw[k]).float(); loss = loss + .5 * r * (F.cross_entropy(lo, k, reduction="none") * w).sum() / w.sum().clamp(min=1)
            opt.zero_grad(); loss.backward(); opt.step(); step += 1; a = min(.99, 1 - 1 / (step + 1))
            if mode != "sup":
              with torch.no_grad(): torch._foreach_lerp_(list(te.parameters()), list(m.parameters()), 1 - a)
        ev = te if "mt" in mode else m; s = f1_score(y[va.cpu().numpy()], prob(ev, X, G, va).argmax(1), average="macro")
        if s > best[0]: best = (s, copy.deepcopy(ev.state_dict()))
    m.load_state_dict(best[1]); return m
os.makedirs("results/oof", exist_ok=True); t0 = time.time(); ix = np.arange(len(y)); K = StratifiedGroupKFold if dis else StratifiedKFold
OOF = {c: np.zeros((len(y), 4), np.float32) for c in todo}; fold = np.zeros(len(y), int)
if UA is not None:
    ok = np.load("data/overlap.npz")["best"] < .8 if dis else np.ones(len(UA), bool); Uf = torch.tensor(UA[ok], device=D); Ug = torch.tensor(UA[GUid], device=D) if GUid is not None else None
for f, (tr, te) in enumerate(K(5, shuffle=True, random_state=pseed).split(ix, y, g)):
    a, b = next(K(8, shuffle=True, random_state=pseed + 100).split(tr, y[tr], g[tr])); va, tr = tr[b], tr[a]; fold[te] = f
    if dis: assert not (set(g[te]) & set(g[np.r_[tr, va]])) and not (set(g[va]) & set(g[tr]))
    cnt = np.zeros(len(uc), np.int64) if clean else uc.copy()
    for i in tr: np.add.at(cnt, full[off[i]:off[i+1]], 1)
    top = np.argsort(-cnt, kind="stable")[:VOCAB - 1]; top = top[(cnt[top] > 0) & (top > 0)]; lut = torch.ones(len(uc), dtype=torch.int32, device=D); lut[0] = 0
    lut[torch.tensor(top, device=D)] = torch.arange(2, len(top) + 2, dtype=torch.int32, device=D)
    X = lut[torch.tensor(L, device=D).long()]; T = [torch.tensor(i, device=D) for i in (tr, va, te)]
    for c in todo:
        if c == "lr":
            from sklearn.feature_extraction.text import TfidfVectorizer; from sklearn.linear_model import LogisticRegression
            tv = TfidfVectorizer(analyzer=lambda r: (lambda s: s + [p + " " + q for p, q in zip(s, s[1:])])([str(t) for t in r if t]), min_df=2, max_features=30000, sublinear_tf=True)
            A = tv.fit_transform(L[tr]); OOF[c][te] = LogisticRegression(C=10, max_iter=200, class_weight="balanced").fit(A, y[tr]).predict_proba(tv.transform(L[te])); continue
        kind, mode = c.split(":"); U = None
        if mode != "sup": src = Uf if kind == "cnn" else Ug; U = torch.cat([lut[src[i:i+8000].long()] for i in range(0, len(src), 8000)])
        OOF[c][te] = prob(fit(kind, mode, X, GL, T[0], T[1], U, GU, 1000 * pseed + f), X, GL, T[2])
    print(proto, pseed, "fold", f, [len(t) for t in T], {c: round(f1_score(y[te], OOF[c][te].argmax(1), average="macro"), 3) for c in todo}, round(time.time() - t0), "s", flush=True)
for c in todo: np.save(f"results/oof/{proto}_{pseed}_{c.replace(':', '-')}.npy", OOF[c])
np.save(f"results/oof/{proto}_{pseed}_fold.npy", fold)
