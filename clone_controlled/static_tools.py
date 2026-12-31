"""Nine published tools (raw results of Durieux et al., ICSE 2020) on the SC_4label contracts that occur in SmartBugs-Wild, against SC_4label labels. -> results/static_tools.json
A contract counts as matched if its comment-free token sequence is identical. Category mapping = the mapping file of the SmartBugs results repository; DE uses delegatecall findings only."""
import json, zipfile, numpy as np, re, hashlib, collections
from common import *
if __name__ == "__main__":
    code, y = load_labeled(); y = np.array(y); H = collections.defaultdict(list); [H[sha(lex(c))].append(i) for i, c in enumerate(code)]
    z = zipfile.ZipFile("data/smartbugs-wild.zip"); ad = {}
    for n in z.namelist():
        if n.endswith(".sol"):
            h = sha(lex(z.read(n).decode("utf-8", "ignore")))
            for i in H.get(h, []): ad.setdefault(i, []).append(n.split("/")[-1][:-4].lower())
    R = {k.lower(): v for k, v in json.load(open("data/smartbugs_results_wild.json")).items()}
    ix = [i for i in ad if any(a in R for a in ad[i])]; T = sorted(next(iter(R.values()))["tools"]); out = dict(matched=len(ad), with_results=len(ix), support={c: int((y[ix] == k).sum()) for k, c in enumerate(CLASSES)}, tools={})
    CAT = {0: "reentrancy", 2: "arithmetic", 3: "time_manipulation"}
    any_ = {c: np.zeros(len(ix), bool) for c in CLASSES}
    for t in T:
        P = np.zeros((len(ix), 4), bool); seen = 0
        for r, i in enumerate(ix):
            a = next(a for a in ad[i] if a in R); q = R[a]["tools"].get(t)
            if q is None: continue
            seen += 1
            for k, c in CAT.items(): P[r, k] = q["categories"].get(c, 0) > 0
            P[r, 1] = any("delegatecall" in v.lower() for v in q["vulnerabilities"])
        d = dict(analyzed=seen, flagged_two_or_more=int((P.sum(1) > 1).sum()))
        for k, c in enumerate(CLASSES):
            tp = int((P[:, k] & (y[ix] == k)).sum()); d[c] = dict(flagged=int(P[:, k].sum()), precision=tp / max(1, int(P[:, k].sum())), recall=tp / max(1, int((y[ix] == k).sum()))); any_[c] |= P[:, k]
        out["tools"][t] = d
    out["label_unsupported_by_any_tool"] = {c: float((~any_[c][y[ix] == k]).mean()) for k, c in enumerate(CLASSES)}
    json.dump(out, open("results/static_tools.json", "w"), indent=1); print(json.dumps({k: v for k, v in out.items() if k != "tools"}))
    for t, d in out["tools"].items(): print("%-12s %5d" % (t, d["analyzed"]), {c: (d[c]["flagged"], round(100 * d[c]["precision"], 1), round(100 * d[c]["recall"], 1)) for c in CLASSES})
