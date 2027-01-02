"""The proposed detector (reachability pruning + 4,096 tokens + CFG) and its controls, evaluated on every task of the paper. usage: full.py cv|robust|transfer|native|export SEED
variants: hyb4k (no pruning), phyb4k (proposed), pgnn, pcnn4k. Same folds, seeds, optimizer, and selection rule as train.py and cgt.py."""
import sys, json, pickle; MODE, S = sys.argv[1], int(sys.argv[2])
sys.argv = ["train.py", "disjoint", str(S), "hyb:sup"]; src = open("train.py").read(); exec(src[:src.index('os.makedirs("results/oof"')])
from common import *; from prune import LIVE; PR = pickle.load(open("data/prune.pkl", "rb")); W = 4096
lab, _ = load_labeled(); N = len(y); C1 = pickle.load(open("data/cfg2_labeled.pkl", "rb")); KEYS = {}
def graph(k, base): return base if k[0] in "LC" and PR["cnt"][k] == 0 else PR["cfg"][k]
GP = Graphs([graph(("L", i), C1[i]) for i in range(N)], DIM)
def encode(sets):                                          # one id space for all texts; 0 = pad
    gid = {}; return {k: [np.array([gid.setdefault(t, len(gid) + 1) for t in lex(c)], np.int64) for c in cs] for k, cs in sets.items()}, gid
def lut_of(seqs, tr, ng):
    c = np.zeros(ng + 1, np.int64); [np.add.at(c, seqs[i], 1) for i in tr]; top = np.argsort(-c, kind="stable")[:VOCAB - 1]; top = top[c[top] > 0]; l = np.ones(ng + 1, np.int32); l[0] = 0; l[top] = np.arange(2, len(top) + 2); return l
def mat(seqs, l):
    X = np.zeros((len(seqs), W), np.int32); [X.__setitem__((i, slice(0, min(W, len(s)))), l[s[:W]]) for i, s in enumerate(seqs)]; return torch.tensor(X, device=D)
def prob2(m, X, G, ids, n=64):
    m.eval()
    with torch.no_grad(): return torch.cat([m(*take(X, G, ids[i:i+n], m.k)).float().softmax(1) for i in range(0, len(ids), n)]).cpu().numpy()
prob = prob2; tt = lambda a: torch.tensor(a, device=D)
def folds(y_, g_, dis=True):
    K = StratifiedGroupKFold if dis else StratifiedKFold; ix = np.arange(len(y_))
    for f, (tr, te) in enumerate(K(5, shuffle=True, random_state=S).split(ix, y_, g_)):
        a, b = next(K(8, shuffle=True, random_state=S + 100).split(tr, y_[tr], g_[tr])); yield f, tr[a], tr[b], te
t0 = time.time()
if MODE == "cv":
    Q, gid = encode(dict(raw=lab, pr=[PR["src"]["L", i] for i in range(N)]))
    for proto, todo in (("disjoint", ("phyb4k", "pcnn4k", "pgnn")), ("randomclean", ("hyb4k", "phyb4k"))):
        O = {k: np.zeros((N, 4), np.float32) for k in todo}
        for f, tr, va, te in folds(y, g, proto == "disjoint"):
            for k in todo:
                p = k[0] == "p"; kind = k[p:p + 3]; q = Q["pr" if p else "raw"]; X = mat(q, lut_of(q, tr, len(gid))); G = GP if p else GL
                O[k][te] = prob(fit(kind, "sup", X, G, tt(tr), tt(va), None, None, 1000 * S + f), X, G, tt(te))
        for k, P in O.items(): np.save(f"results/oof/{proto}_{S}_abl-{k}.npy", P); print(proto, S, k, round(100 * f1_score(y, P.argmax(1), average="macro"), 1), round(time.time() - t0), "s", flush=True)
if MODE == "robust":
    R = pickle.load(open("data/robust.pkl", "rb")); from prune import addlive, prune; from keyword_rule import rule; E4 = ["rename", "deadcall", "deadtime", "deaddelegate"]; KD = ["clean"] + E4 + ["livetime"]
    bad = lambda r: "err" in r or not len(r["X"]); pick = np.array([i for i in R["pick"] if not any(bad(R["R"][i, k]) for k in E4) and not any(bad(PR["cfg"][a, i]) for a in ("live", "plive", "prename")) and not bad(graph(("L", i), C1[i]))]); print("contracts", len(pick))
    T = {("raw", "clean"): [lab[i] for i in pick], ("pr", "clean"): [PR["src"]["L", i] for i in pick], ("raw", "livetime"): [PR["src"]["live", i] for i in pick], ("pr", "livetime"): [PR["src"]["plive", i] for i in pick], ("pr", "rename"): [PR["src"]["prename", i] for i in pick]}
    H = {("raw", "clean"): [C1[i] for i in pick], ("pr", "clean"): [graph(("L", i), C1[i]) for i in pick], ("raw", "livetime"): [PR["cfg"]["live", i] for i in pick], ("pr", "livetime"): [PR["cfg"]["plive", i] for i in pick], ("pr", "rename"): [PR["cfg"]["prename", i] for i in pick]}
    for k in E4: T["raw", k] = [R["code"][i, k] for i in pick]; H["raw", k] = [R["R"][i, k] for i in pick]
    for k in E4[1:]:                                        # pruning restores the unedited contract: checked token by token, then its graph is reused
        T["pr", k] = [prune(R["code"][i, k])[0] for i in pick]; assert all(lex(a) == lex(b) for a, b in zip(T["pr", k], T["pr", "clean"])); H["pr", k] = H["pr", "clean"]
    Q, gid = encode({**T, "Lraw": lab, "Lpr": [PR["src"]["L", i] for i in range(N)]}); HG = {k: Graphs(v, DIM) for k, v in H.items()}; V = ["cnn4k", "gnn", "hyb4k", "pcnn4k", "pgnn", "phyb4k"]; out = {m: {k: np.full(len(pick), -1) for k in KD} for m in V + ["keyword", "pkeyword"]}
    for k in KD: out["keyword"][k] = np.array([rule(c) for c in T["raw", k]]); out["pkeyword"][k] = np.array([rule(c) for c in T["pr", k]])
    for f, tr, va, te in folds(y, g):
        w = np.where(np.isin(pick, te))[0]
        for m in V:
            p = m[0] == "p"; kind = m[p:p + 3]; a = "pr" if p else "raw"; q = Q["L" + a]; l = lut_of(q, tr, len(gid)); n = fit(kind, "sup", mat(q, l), GP if p else GL, tt(tr), tt(va), None, None, 1000 * S + f)
            for k in KD: out[m][k][w] = prob(n, mat(Q[a, k], l), HG[a, k], tt(w)).argmax(1)
    yp = y[pick]; J = dict(n=len(pick), support=np.bincount(yp, minlength=4).tolist(), models={m: {k: dict(acc=float((v == yp).mean()), macro=float(f1_score(yp, v, average="macro")), changed=float((v != d["clean"]).mean())) for k, v in d.items()} for m, d in out.items()})
    json.dump(J, open(f"results/full_robust_{S}.json", "w"), indent=1); [print(S, m, {k: round(100 * v["acc"], 1) for k, v in d.items()}) for m, d in J["models"].items()]; print(round(time.time() - t0), "s")
if MODE in ("transfer", "native"):
    NM = ["RE", "OF", "UC"]; s = open("cgt.py", encoding="utf-8").read(); a = s.index('from common import *; from keyword_rule'); b = s.index('if MODE == "transfer":'); exec(s[a:b]); ccode = code; CB = C; res = dict(built=int(built.sum())); GCp = Graphs([graph(("C", k), CB.get(k)) for k in ids], DIM); pc = [PR["src"]["C", k] for k in ids]
    Q, gid = encode(dict(raw=ccode, pr=pc, Lraw=lab, Lpr=[PR["src"]["L", i] for i in range(N)])); al = torch.arange(len(ids), device=D)
    if MODE == "transfer":
        keep = np.where(~clone)[0]; pm = np.random.default_rng(S).permutation(keep); va, tr = pm[:220], pm[220:]; P_ = {}
        for m in ("hyb4k", "phyb4k"):
            p = m[0] == "p"; q = Q["Lpr" if p else "Lraw"]; l = lut_of(q, tr, len(gid)); n = fit("hyb", "sup", mat(q, l), GP if p else GL, tt(tr), tt(va), None, None, S); P = prob(n, mat(Q["pr" if p else "raw"], l), GCp if p else GC, al); res[m] = met(P.argmax(1) == 0, P[:, 0], YC[:, 0]); P_[m] = P; print(S, m, res[m], flush=True)
        np.savez(f"results/oof/full_transfer_{S}.npz", **P_)
    else:
        i0, i1 = s.index("    class NetB(Net):"), s.index("    for f, (tr, te) in enumerate(SG("); import textwrap; from sklearn.model_selection import StratifiedGroupKFold as SG; YT = tt(YC).float(); M_ = None; strat = YC[:, 0] + 1; NC = len(ids); body = textwrap.dedent(s[i0:i1]).replace("range(0, len(ii), 256)", "range(0, len(ii), 64)").replace("ii[i:i+256]", "ii[i:i+64]").replace('np.zeros((N, 3)', 'np.zeros((NC, 3)').replace('("lr", "cnn", "gnn", "hyb")', '("hyb4k", "phyb4k")'); GR = GC; exec(body)
        for f, (tr, te) in enumerate(SG(5, shuffle=True, random_state=S).split(np.zeros(NC), strat, gc)):
            a, b = next(SG(6, shuffle=True, random_state=S + 100).split(tr, strat[tr], gc[tr])); va, tr = tr[b], tr[a]
            for k in OO:
                p = k[0] == "p"; q = Q["pr" if p else "raw"]; X = mat(q, lut_of(q, tr, len(gid))); GC = GCp if p else GR
                m = fitb("hyb", X, tt(tr), tt(va), 1000 * S + f); h = thr(sig(m, X, tt(va)), YC[va]); OO[k][te] = sig(m, X, tt(te)); TH[k][te] = OO[k][te] >= h
        for k in OO: res[k] = {n: met(TH[k][:, j], OO[k][:, j], YC[:, j]) for j, n in enumerate(NM)}; print(S, k, {n: {a: round(b, 3) for a, b in v.items()} for n, v in res[k].items()}, flush=True)
        np.savez(f"results/oof/full_native_{S}.npz", **OO, **{"th_" + k: v for k, v in TH.items()})
    json.dump(res, open(f"results/full_{MODE}_{S}.json", "w"), indent=1); print(round(time.time() - t0), "s")
if MODE == "export":                                       # one model for the gateway test
    a, b = next(StratifiedGroupKFold(8, shuffle=True, random_state=0).split(np.arange(N), y, g)); Q, gid = encode(dict(pr=[PR["src"]["L", i] for i in range(N)])); l = lut_of(Q["pr"], a, len(gid)); m = fit("hyb", "sup", mat(Q["pr"], l), GP, tt(a), tt(b), None, None, 0)
    torch.save(dict(dim=DIM, sd={k: v.cpu() for k, v in m.state_dict().items()}, vocab={t: int(l[i]) for t, i in gid.items() if l[i] > 1}, W=W), "results/full.pt"); print("saved", sum(p.numel() for p in m.parameters()))
