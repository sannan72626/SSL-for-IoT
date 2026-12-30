"""External test on SmartBugs Curated (hand-labeled) + latency. Models trained on SC_4label minus near-clones of the test contracts."""
import sys, zipfile, json, os, time, pickle
if __name__ == "__main__":
    import numpy as np
    from multiprocessing import Pool
    sys.argv = ["x", "labeled", "0", "0"]; import cfg
    from common import *; from overlap import sh; from keyword_rule import rule
    z = zipfile.ZipFile("data/curated.zip"); nm = sorted(n for n in z.namelist() if n.endswith(".sol")); cat = [n.split("/")[-2] for n in nm]; code = [z.read(n).decode("utf-8", "ignore") for n in nm]
    if not os.path.exists("data/cfg_curated.pkl"):
        with Pool(4) as p: pickle.dump(dict(p.map(cfg.one, list(enumerate(code)), chunksize=8)), open("data/cfg_curated.pkl", "wb"))
    cc = pickle.load(open("data/cfg_curated.pkl", "rb")); lc, _ = load_labeled(); A = [set(sh(c).tolist()) for c in lc]; B = [set(sh(c).tolist()) for c in code]
    J = np.array([[len(a & b) / len(a | b) for b in B] for a in A]); clone = J.max(1) >= .8
    sys.argv = ["train.py", "disjoint", "0", "hyb:sup"]; src = open("train.py").read(); exec(src[:src.index('os.makedirs("results/oof"')])     # reuse model + loop definitions only
    # rebuild ids with the global lexer dictionary order used in encode.py
    gid = {}; [gid.setdefault(t, len(gid) + 1) for c in lc for t in lex(c)]
    Xc = np.zeros((len(code), MAXLEN), np.int64)
    for i, c in enumerate(code): q = [gid.get(t, -1) for t in lex(c)[:MAXLEN]]; Xc[i, :len(q)] = q
    GC = Graphs([cc.get(i) for i in range(len(code))], DIM); keep = np.where(~clone)[0]; cat = np.array(cat); R = {}
    grp = {"RE": cat == "reentrancy", "OF": cat == "arithmetic", "TP": cat == "time_manipulation"}; low = cat == "unchecked_low_level_calls"
    def score(name, P):
        r = dict({f"recall_{k}": float((P[m] == CLASSES.index(k)).mean()) for k, m in grp.items()}, unchecked_call_predicted_RE=float((P[low] == 0).mean())); R.setdefault(name, []).append(r)
    score("Keyword rule", np.array([rule(c) for c in code]))
    hits = [None if "err" in cc[i] else cc[i]["hits"] for i in range(len(code))]
    def fr(m, h): return float(np.mean([hits[i] is not None and any(x.startswith(h) for x in hits[i]) for i in np.where(m)[0]]))
    R["Slither"] = [dict(recall_RE=fr(grp["RE"], "reentrancy"), recall_OF=0.0, recall_TP=fr(grp["TP"], "timestamp"), unchecked_call_predicted_RE=fr(low, "reentrancy"))]
    lat = {}
    for s in range(3):
        rng = np.random.default_rng(s); pm = rng.permutation(keep); va, tr = pm[:220], pm[220:]
        cnt = np.zeros(len(uc), np.int64); [np.add.at(cnt, full[off[i]:off[i+1]], 1) for i in tr]
        top = np.argsort(-cnt, kind="stable")[:VOCAB - 1]; top = top[(cnt[top] > 0) & (top > 0)]; lut = np.ones(len(uc) + 1, np.int32); lut[0] = 0; lut[top] = np.arange(2, len(top) + 2); lut[-1] = 1
        X, XC = torch.tensor(lut[L], device=D), torch.tensor(lut[Xc], device=D)
        for k in ("cnn", "gnn", "hyb"):
            m = fit(k, "sup", X, GL, torch.tensor(tr, device=D), torch.tensor(va, device=D), None, None, s); score(k, prob(m, XC, GC, torch.arange(len(code), device=D)).argmax(1))
            if s == 0:
                t = []
                with torch.no_grad():
                    for i in range(120): b = torch.tensor([i], device=D); inp = take(XC, GC, b, k); torch.cuda.synchronize(); q = time.perf_counter(); m(*inp); torch.cuda.synchronize(); t.append(time.perf_counter() - q)
                    lat[k] = dict(gpu_ms=1e3 * float(np.median(t[20:])), params=sum(p.numel() for p in m.parameters())); mc = m.cpu(); t = []
                    for i in range(120): b = torch.tensor([i], device=D); inp = take(XC, GC, b, k); inp = (inp[0].cpu() if inp[0] is not None else None, tuple(v.cpu() if torch.is_tensor(v) else v for v in inp[1]) if inp[1] is not None else None); q = time.perf_counter(); mc(*inp); t.append(time.perf_counter() - q)
                    lat[k]["cpu_ms"] = 1e3 * float(np.median(t[20:]))
    lr = pickle.load(open("data/cfg_labeled.pkl", "rb")); q = [r["t_cfg"] for r in lr.values() if "err" not in r]
    out = dict(n={k: int(m.sum()) for k, m in {**grp, "unchecked": low}.items()}, compiled=sum(h is not None for h in hits), labeled_removed_as_clones=int(clone.sum()), curated_with_clone=int((J.max(0) >= .8).sum()),
        models={k: {a: [round(float(np.mean([r[a] for r in v])), 3), round(float(np.std([r[a] for r in v])), 3)] for a in v[0]} for k, v in R.items()}, inference=lat, cfg_seconds=dict(median=float(np.median(q)), p95=float(np.percentile(q, 95))))
    json.dump(out, open("results/external.json", "w"), indent=1); print(json.dumps(out, indent=1))
