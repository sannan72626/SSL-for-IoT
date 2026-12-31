"""usage: ablate.py seed   Clone-disjoint ablations with the folds and training loop of train.py -> results/oof/disjoint_<seed>_abl-*.npy
gnn-noedge: node features only; gnn-nosem: node types and IR operations only (8 semantic flags zeroed); gnn-type: node types only; gnn-L / LS / LSC: relational GNN with local def-use, storage, and call edges added; cnn4k: CNN on 4,096 tokens; bag: logistic regression on pooled node features"""
import sys, pickle; S = int(sys.argv[1]); ONLY = sys.argv[2].split(",") if len(sys.argv) > 2 else None; sys.argv = ["train.py", "disjoint", str(S), "gnn:sup"]
src = open("train.py").read(); exec(src[:src.index('os.makedirs("results/oof"')])
C2 = pickle.load(open("data/cfg2_labeled.pkl", "rb")); recs = [C2.get(i) for i in range(len(y))]; NTY = DIM - 8 - 6 - 18
def rel(keys):
    out = []
    for r in recs:
        if r is None or "err" in r or not len(r["X"]): out.append(None); continue
        e = np.concatenate([np.c_[r[k], np.full(len(r[k]), j)] for j, k in enumerate(keys)]); out.append(dict(X=r["X"], E=e.astype(np.int32)))
    return out
class RGraphs(Graphs):                                   # third edge column = relation id
    def __init__(s, rs, d, nr):
        q = [None if r is None else dict(X=r["X"], E=r["E"][:, :2]) for r in rs]; super().__init__(q, d); s.r = torch.tensor(np.concatenate([np.zeros(0, int) if r is None else r["E"][:, 2] for r in rs]), device=D).long(); s.nr = nr
    def batch(s, b):
        X, E, gi, n = super().batch(b); e = s.e[b]; st = e.cumsum(0) - e; ei = torch.repeat_interleave(torch.arange(len(b), device=D), e); ej = s.eo[b][ei] + torch.arange(len(ei), device=D) - st[ei]; return X, (E, s.r[ej]), gi, n
class RNet(nn.Module):
    def __init__(s, kind, nr=1):
        super().__init__(); s.k = "gnn"; nr = NR; s.i = nn.Linear(DIM, 64); s.g = nn.ModuleList(nn.ModuleList(GraphConv(64, 64) for _ in range(nr)) for _ in range(3)); s.f = nn.Linear(128, 256); s.o = nn.Linear(256, 4); s.dr = nn.Dropout(.5)
    def forward(s, x, gr, aug=False):
        X, (E, r), b, n = gr; v = F.relu(s.i(X))
        for L_ in s.g: v = v + F.relu(sum(c(v, E[:, r == j]) for j, c in enumerate(L_)))
        return s.o(s.dr(F.relu(s.f(torch.cat([global_mean_pool(v, b, n), global_max_pool(v, b, n)], 1)))))
Net0 = Net; J = {}
def zero(rs, a, b, noe=False):
    o = []
    for r in rs:
        if r is None or "err" in r or not len(r["X"]): o.append(None); continue
        X = r["X"].copy(); X[:, a:b] = 0; o.append(dict(X=X, E=np.zeros((0, 2), np.int32) if noe else r["E"]))
    return o
J["gnn-noedge"] = (Net0, lambda: Graphs(zero(recs, 0, 0, True), DIM)); J["gnn-nosem"] = (Net0, lambda: Graphs(zero(recs, DIM - 8, DIM), DIM)); J["gnn-type"] = (Net0, lambda: Graphs(zero(recs, NTY, DIM), DIM))
for nm, ks in (("gnn-L", "EL"), ("gnn-LS", "ELS"), ("gnn-LSC", "ELSC")): J[nm] = (RNet, lambda ks=ks: RGraphs(rel(ks), DIM, len(ks)))
J["cnn4k"] = (Net0, None); J["bag"] = None; ix = np.arange(len(y)); FO = []
for f, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=S).split(ix, y, g)): a, b = next(StratifiedGroupKFold(8, shuffle=True, random_state=S + 100).split(tr, y[tr], g[tr])); FO.append((tr[a], tr[b], te))
for nm, v in J.items():
    if ONLY and nm not in ONLY: continue
    t0 = time.time(); O = np.zeros((len(y), 4), np.float32)
    if nm == "bag":
        from sklearn.linear_model import LogisticRegression; from sklearn.preprocessing import StandardScaler; from sklearn.pipeline import make_pipeline
        B = np.array([np.zeros(2 * DIM) if r is None or "err" in r or not len(r["X"]) else np.r_[np.log1p(r["X"].sum(0)), r["X"].max(0)] for r in recs])
        for tr, va, te in FO: q = np.r_[tr, va]; O[te] = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=2000, class_weight="balanced")).fit(B[q], y[q]).predict_proba(B[te])
    else:
        Net = v[0]; NR = {"gnn-L": 2, "gnn-LS": 3, "gnn-LSC": 4}.get(nm, 1); G = v[1]() if v[1] else None
        for f, (tr, va, te) in enumerate(FO):
            T = [torch.tensor(i, device=D) for i in (tr, va, te)]; X = torch.zeros(len(y), 1, device=D)
            if nm == "cnn4k":
                cnt = np.zeros(len(uc), np.int64); [np.add.at(cnt, full[off[i]:off[i+1]], 1) for i in tr]; top = np.argsort(-cnt, kind="stable")[:VOCAB - 1]; top = top[(cnt[top] > 0) & (top > 0)]; lut = np.ones(len(uc), np.int32); lut[0] = 0; lut[top] = np.arange(2, len(top) + 2)
                A = np.zeros((len(y), 4096), np.int32); [A.__setitem__((i, slice(0, min(4096, off[i+1] - off[i]))), lut[full[off[i]:off[i+1]][:4096]]) for i in ix]; X = torch.tensor(A, device=D)
            O[te] = prob(fit("cnn" if nm == "cnn4k" else "gnn", "sup", X, G, T[0], T[1], None, None, 1000 * S + f), X, G, T[2])
    np.save(f"results/oof/disjoint_{S}_abl-{nm}.npy", O); print(S, nm, round(100 * f1_score(y, O.argmax(1), average="macro"), 1), round(time.time() - t0), "s", flush=True)
