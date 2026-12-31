"""Manually checked labels with negatives: Consolidated Ground Truth (CGT, di Angelo and Salzer). usage: cgt.py prep | cgt.py transfer|native SEED
prep     : file-level labels RE (SWC-107), OF (101), UC (104, unchecked call) from non-synthetic sets; conflicting files dropped; clone clusters; overlap with SC_4label
transfer : models trained on SC_4label (minus near-clones of CGT files) scored on CGT reentrancy labels
native   : models trained on CGT itself, multi-label with masked loss, clone-disjoint 5-fold"""
import sys, csv, json, pickle, collections; csv.field_size_limit(10**9); MODE = sys.argv[1]; S = int(sys.argv[2]) if len(sys.argv) > 2 else 0
import numpy as np; LAB = {"107": 0, "101": 1, "104": 2}; NM = ["RE", "OF", "UC"]
if MODE == "prep":
    import scipy.sparse as sp; from scipy.sparse.csgraph import connected_components; from common import *; from overlap import sh
    V = collections.defaultdict(lambda: [set(), set(), set()]); src = collections.Counter()
    for r in csv.DictReader(open("data/cgt/consolidated.csv", encoding="utf-8"), delimiter=";"):
        if r["fp_sol"] and r["swc"] in LAB and r["dataset"] != "SolidiFI": V[r["fp_sol"]][LAB[r["swc"]]].add(r["property_holds"]); src[(r["dataset"], r["swc"], r["property_holds"])] += 1
    ids = []; Y = []; conf = [0] * 3
    for k in sorted(V):
        l = []
        for j, s in enumerate(V[k]): conf[j] += len(s) == 2; l.append(1 if s == {"t"} else 0 if s == {"f"} else -1)
        if max(l) >= 0: ids.append(k); Y.append(l)
    code = [open(f"data/cgt/source/{k}.sol", encoding="utf-8", errors="ignore").read() for k in ids]; Y = np.array(Y); A = [sh(c) for c in code]; lc, ly = load_labeled(); B = [sh(c) for c in lc]; v = np.unique(np.concatenate(A + B))
    mk = lambda R: sp.csr_matrix((np.ones(sum(map(len, R)), np.float32), np.concatenate([np.searchsorted(v, s) for s in R]), np.cumsum([0] + [len(r) for r in R])), shape=(len(R), len(v)))
    a, b = mk(A), mk(B); na, nb = np.array(list(map(len, A))), np.array(list(map(len, B))); I = (a @ a.T).toarray(); Jm = I / (na[:, None] + na[None] - I); I2 = (b @ a.T).toarray(); J2 = I2 / (nb[:, None] + na[None] - I2)
    n, g = connected_components(sp.csr_matrix(Jm >= .8)); np.savez("data/cgt/meta.npz", ids=np.array(ids), Y=Y, g=g, sc_clone=J2.max(1) >= .8); y4 = np.array(ly); near = J2.argmax(0); m = J2.max(0) >= .8
    q = m & (Y[:, 0] >= 0); out = dict(files=len(ids), clusters=int(n), counts={x: dict(pos=int((Y[:, j] == 1).sum()), neg=int((Y[:, j] == 0).sum()), conflicting=conf[j]) for j, x in enumerate(NM)}, cgt_files_with_sc4_clone=int(m.sum()), sc4_removed=int((J2.max(1) >= .8).sum()),
        sc4_RE_label_vs_cgt=dict(sc4_RE_cgt_pos=int((q & (y4[near] == 0) & (Y[:, 0] == 1)).sum()), sc4_RE_cgt_neg=int((q & (y4[near] == 0) & (Y[:, 0] == 0)).sum()), sc4_other_cgt_pos=int((q & (y4[near] != 0) & (Y[:, 0] == 1)).sum()), sc4_other_cgt_neg=int((q & (y4[near] != 0) & (Y[:, 0] == 0)).sum())))
    json.dump(out, open("results/cgt_audit.json", "w"), indent=1); print(json.dumps(out)); sys.exit()
sys.argv = ["train.py", "disjoint", str(S), "gnn:sup,hyb:sup,cnn:sup".replace(",", ",")]; src = open("train.py").read(); exec(src[:src.index('os.makedirs("results/oof"')])
from common import *; from keyword_rule import rule; from sklearn.metrics import roc_auc_score, average_precision_score
Q = np.load("data/cgt/meta.npz"); ids = [str(k) for k in Q["ids"]]; YC, gc, clone = Q["Y"], Q["g"], Q["sc_clone"]; code = [open(f"data/cgt/source/{k}.sol", encoding="utf-8", errors="ignore").read() for k in ids]; C = pickle.load(open("data/cfg2_cgt.pkl", "rb")); rc = [C.get(k) for k in ids]; built = np.array([r is not None and "err" not in r and len(r["X"]) > 0 for r in rc]); GC = Graphs(rc, DIM)
def met(p, s, l):                                          # binary metrics on contracts with a label
    m = l >= 0; p, l = p[m].astype(bool), l[m]; tp = (p & (l == 1)).sum(); r = dict(n=int(m.sum()), pos=int((l == 1).sum()), precision=float(tp / max(1, p.sum())), recall=float(tp / (l == 1).sum()), fpr=float((p & (l == 0)).sum() / (l == 0).sum())); r["f1"] = 2 * r["precision"] * r["recall"] / max(1e-9, r["precision"] + r["recall"])
    if s is not None: r.update(auc=float(roc_auc_score(l, s[m])), ap=float(average_precision_score(l, s[m])))
    return r
sl = lambda pre: np.array([r is not None and "err" not in r and any(h.startswith(pre) for h in r["hits"]) for r in rc]); has = lambda ks: np.array([bool(set(lex(c)) & ks) for c in code])
base = dict(keyword_RE=met(np.array([rule(c) == 0 for c in code]), None, YC[:, 0]), slither_RE=met(sl("reentrancy"), None, YC[:, 0]), slither_RE_eth=met(sl("reentrancy-eth"), None, YC[:, 0]), slither_UC=met(sl("unchecked-") , None, YC[:, 2]), keyword_UC=met(has({"call", "send"}), None, YC[:, 2])); R = dict(base=base, built=int(built.sum()))
if MODE == "transfer":
    gid = {}; [gid.setdefault(t, len(gid) + 1) for c in load_labeled()[0] for t in lex(c)]; Xc = np.zeros((len(code), MAXLEN), np.int64)
    for i, c in enumerate(code): q = [gid.get(t, -1) for t in lex(c)[:MAXLEN]]; Xc[i, :len(q)] = q
    keep = np.where(~clone)[0]; pm = np.random.default_rng(S).permutation(keep); va, tr = pm[:220], pm[220:]; cnt = np.zeros(len(uc), np.int64); [np.add.at(cnt, full[off[i]:off[i+1]], 1) for i in tr]
    top = np.argsort(-cnt, kind="stable")[:VOCAB - 1]; top = top[(cnt[top] > 0) & (top > 0)]; lut = np.ones(len(uc) + 1, np.int32); lut[0] = 0; lut[top] = np.arange(2, len(top) + 2); lut[-1] = 1; X, XC = torch.tensor(lut[L], device=D), torch.tensor(lut[Xc], device=D); R["train_n"] = len(tr)
    for k in ("cnn", "gnn", "hyb"): P = prob(fit(k, "sup", X, GL, torch.tensor(tr, device=D), torch.tensor(va, device=D), None, None, S), XC, GC, torch.arange(len(code), device=D)); R[k] = met(P.argmax(1) == 0, P[:, 0], YC[:, 0]); print(S, k, R[k], flush=True)
else:
    gid = {}; F_ = [np.array([gid.setdefault(t, len(gid) + 1) for t in lex(c)][:4096], np.int64) for c in code]; YT = torch.tensor(YC, device=D).float(); N = len(code); from sklearn.model_selection import StratifiedGroupKFold as SG; strat = YC[:, 0] + 1
    class NetB(Net):
        def __init__(s, kind): super().__init__(kind); s.o = nn.Linear(256, 3)
    OO = {k: np.zeros((N, 3), np.float32) for k in ("lr", "cnn", "gnn", "hyb")}; TH = {k: np.zeros((N, 3), bool) for k in OO}
    def fitb(kind, X, tr, va, seed):
        torch.manual_seed(seed); m = NetB(kind).to(D); opt = torch.optim.Adam(m.parameters(), 1e-3); M_ = YT >= 0; pw = torch.stack([((YT[tr] == 0) & M_[tr]).sum(0).float() / ((YT[tr] == 1) & M_[tr]).sum(0).clamp(min=1)])[0].clamp(max=20); best = (-1, None)
        for e in range(30):
            m.train(); p = tr[torch.randperm(len(tr), device=D)]
            for i in range(0, len(p) - 31, 32):
                b = p[i:i+32]; lo = m(*take(X, GC, b, kind)).float(); l = F.binary_cross_entropy_with_logits(lo, YT[b].clamp(min=0), pos_weight=pw, reduction="none"); loss = (l * M_[b]).sum() / M_[b].sum().clamp(min=1); opt.zero_grad(); loss.backward(); opt.step()
            s = sig(m, X, va); v = YC[va.cpu().numpy()]; a = np.mean([average_precision_score(v[v[:, j] >= 0, j], s[v[:, j] >= 0, j]) for j in range(3)])
            if a > best[0]: best = (a, copy.deepcopy(m.state_dict()))
        m.load_state_dict(best[1]); return m
    def sig(m, X, ii):
        m.eval()
        with torch.no_grad(): return torch.cat([m(*take(X, GC, ii[i:i+256], m.k)).float().sigmoid() for i in range(0, len(ii), 256)]).cpu().numpy()
    def thr(s, v):                                       # threshold maximizing F1 on validation data
        o = []
        for j in range(3): m = v[:, j] >= 0; c = np.unique(s[m, j]); f = [f1_score(v[m, j], s[m, j] >= t) for t in c]; o.append(c[int(np.argmax(f))])
        return np.array(o)
    for f, (tr, te) in enumerate(SG(5, shuffle=True, random_state=S).split(np.zeros(N), strat, gc)):
        a, b = next(SG(6, shuffle=True, random_state=S + 100).split(tr, strat[tr], gc[tr])); va, tr = tr[b], tr[a]; cnt = np.zeros(len(gid) + 1, np.int64); [np.add.at(cnt, F_[i], 1) for i in tr]; top = np.argsort(-cnt, kind="stable")[:VOCAB - 1]; top = top[cnt[top] > 0]; lut = np.ones(len(gid) + 1, np.int64); lut[top] = np.arange(2, len(top) + 2)
        X = np.zeros((N, MAXLEN), np.int64); [X.__setitem__((i, slice(0, min(MAXLEN, len(F_[i])))), lut[F_[i][:MAXLEN]]) for i in range(N)]; X = torch.tensor(X, device=D); T = [torch.tensor(i, device=D) for i in (tr, va, te)]
        for k in ("cnn", "gnn", "hyb"): m = fitb(k, X, T[0], T[1], 1000 * S + f); h = thr(sig(m, X, T[1]), YC[va]); OO[k][te] = sig(m, X, T[2]); TH[k][te] = OO[k][te] >= h
        from sklearn.feature_extraction.text import TfidfVectorizer; from sklearn.linear_model import LogisticRegression
        tv = TfidfVectorizer(analyzer=lambda c: [str(t) for t in lex(c)], min_df=2, sublinear_tf=True); A_ = tv.fit_transform([code[i] for i in tr]); Av, At = tv.transform([code[i] for i in va]), tv.transform([code[i] for i in te]); sv = np.zeros((len(va), 3))
        for j in range(3): m = YC[tr, j] >= 0; q = LogisticRegression(C=10, max_iter=500, class_weight="balanced").fit(A_[m], YC[tr][m, j]); sv[:, j] = q.predict_proba(Av)[:, 1]; OO["lr"][te, j] = q.predict_proba(At)[:, 1]
        TH["lr"][te] = OO["lr"][te] >= thr(sv, YC[va])
    for k in OO: R[k] = {n: met(TH[k][:, j], OO[k][:, j], YC[:, j]) for j, n in enumerate(NM)}; print(S, k, {n: {a: round(b, 3) for a, b in v.items()} for n, v in R[k].items()}, flush=True)
    np.savez(f"results/oof/cgt_native_{S}.npz", **OO)
json.dump(R, open(f"results/cgt_{MODE}_{S}.json", "w"), indent=1); print(json.dumps(R["base"]))
