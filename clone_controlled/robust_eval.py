"""usage: robust_eval.py SEED -> results/robust_<seed>.json   (see robust.py)"""
import sys, pickle, json; S = int(sys.argv[1]); sys.argv = ["train.py", "disjoint", str(S), "cnn:sup,gnn:sup,hyb:sup"]
src = open("train.py").read(); exec(src[:src.index('os.makedirs("results/oof"')])
from common import *; from keyword_rule import rule; from robust import KIND
R = pickle.load(open("data/robust.pkl", "rb")); pick = np.array(R["pick"]); code, _ = load_labeled(); gid = {}; [gid.setdefault(t, len(gid) + 1) for c in code for t in lex(c)]
ok = np.array([all("err" not in R["R"][(int(i), k)] for k in KIND) for i in pick]); pick = pick[ok]; C2 = pickle.load(open("data/cfg2_labeled.pkl", "rb")); out = {m: {k: np.full(len(pick), -1) for k in ["clean"] + KIND} for m in ("keyword", "cnn", "gnn", "hyb")}
def ids(c): q = [gid.get(t, -1) for t in lex(c)[:MAXLEN]]; return q + [0] * (MAXLEN - len(q))
V = {"clean": ([code[i] for i in pick], [C2[i] for i in pick]), **{k: ([R["code"][(int(i), k)] for i in pick], [R["R"][(int(i), k)] for i in pick]) for k in KIND}}
for k, (cs, _) in V.items(): out["keyword"][k] = np.array([rule(c) for c in cs])
XX = {k: np.array([ids(c) for c in cs]) for k, (cs, _) in V.items()}; GG = {k: Graphs(r, DIM) for k, (_, r) in V.items()}; ix = np.arange(len(y))
for f, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=S).split(ix, y, g)):
    a, b = next(StratifiedGroupKFold(8, shuffle=True, random_state=S + 100).split(tr, y[tr], g[tr])); va, tr = tr[b], tr[a]; cnt = np.zeros(len(uc), np.int64); [np.add.at(cnt, full[off[i]:off[i+1]], 1) for i in tr]
    top = np.argsort(-cnt, kind="stable")[:VOCAB - 1]; top = top[(cnt[top] > 0) & (top > 0)]; lut = np.ones(len(uc) + 1, np.int32); lut[0] = 0; lut[top] = np.arange(2, len(top) + 2); lut[-1] = 1; X = torch.tensor(lut[L], device=D); T = [torch.tensor(i, device=D) for i in (tr, va)]; w = np.where(np.isin(pick, te))[0]
    for m in ("cnn", "gnn", "hyb"):
        n = fit(m, "sup", X, GL, T[0], T[1], None, None, 1000 * S + f)
        for k in V: out[m][k][w] = prob(n, torch.tensor(lut[XX[k]], device=D), GG[k], torch.tensor(w, device=D)).argmax(1)
yp = y[pick]; J = dict(n=len(pick), support=np.bincount(yp, minlength=4).tolist()); tgt = {"deadcall": 0, "deadtime": 3, "deaddelegate": 1}
for m, d in out.items():
    J[m] = {k: dict(acc=float((d[k] == yp).mean()), changed=float((d[k] != d["clean"]).mean()), **(dict(flipped_to_target=float((d[k][(yp != tgt[k]) & (d["clean"] == yp)] == tgt[k]).mean())) if k in tgt else {})) for k in d}
json.dump(J, open(f"results/robust_{S}.json", "w"), indent=1); print(json.dumps(J))
