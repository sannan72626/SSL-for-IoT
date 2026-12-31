"""Full-length input controls: the same CNN on the first 4,096 instead of 512 tokens, and logistic regression on all tokens. usage: coverage.py cv|external|transfer|native|robust SEED
cv       : random-clean and clone-disjoint folds -> results/oof/{randomclean,disjoint}_<seed>_abl-{cnn4k,lrfull,hyb4k}.npy
others   : the evaluation of external.py / cgt.py / robust_eval.py with only the input length changed -> results/*4k*.json"""
import sys; MODE, S = sys.argv[1], int(sys.argv[2]); W = 4096
def sub(s, *rs):
    for a, b, n in rs: assert s.count(a) == n, (a, s.count(a)); s = s.replace(a, b)
    return s
L4 = "\nL4 = np.zeros((len(y), 4096), np.int64); [L4.__setitem__((i, slice(0, min(4096, off[i+1] - off[i]))), full[off[i]:off[i+1]][:4096]) for i in range(len(y))]\n"
if MODE == "cv":
    sys.argv = ["train.py", "disjoint", str(S), "hyb:sup"]; src = open("train.py").read(); exec(src[:src.index('os.makedirs("results/oof"')]); exec(L4)
    from sklearn.feature_extraction.text import TfidfVectorizer; from sklearn.linear_model import LogisticRegression; ix = np.arange(len(y))
    for proto, K in (("randomclean", StratifiedKFold), ("disjoint", StratifiedGroupKFold)):
        nets = ["cnn4k"] if proto == "randomclean" else ["hyb4k"]; O = {k: np.zeros((len(y), 4), np.float32) for k in nets + ["lrfull"]}; t0 = time.time()
        for f, (tr, te) in enumerate(K(5, shuffle=True, random_state=S).split(ix, y, g)):
            a, b = next(K(8, shuffle=True, random_state=S + 100).split(tr, y[tr], g[tr])); va, tr = tr[b], tr[a]; cnt = np.zeros(len(uc), np.int64); [np.add.at(cnt, full[off[i]:off[i+1]], 1) for i in tr]
            top = np.argsort(-cnt, kind="stable")[:VOCAB - 1]; top = top[(cnt[top] > 0) & (top > 0)]; lut = np.ones(len(uc), np.int32); lut[0] = 0; lut[top] = np.arange(2, len(top) + 2); X = torch.tensor(lut[L4], device=D); T = [torch.tensor(i, device=D) for i in (tr, va, te)]
            for n in nets: O[n][te] = prob(fit(n[:3], "sup", X, GL, T[0], T[1], None, None, 1000 * S + f), X, GL, T[2])
            tv = TfidfVectorizer(analyzer=lambda i: (lambda s: s + [p + " " + q for p, q in zip(s, s[1:])])([str(t) for t in full[off[i]:off[i+1]]]), min_df=2, max_features=30000, sublinear_tf=True)
            O["lrfull"][te] = LogisticRegression(C=10, max_iter=200, class_weight="balanced").fit(tv.fit_transform(tr), y[tr]).predict_proba(tv.transform(te))
        for n, P in O.items(): np.save(f"results/oof/{proto}_{S}_abl-{n}.npy", P); print(proto, S, n, round(100 * f1_score(y, P.argmax(1), average="macro"), 1), round(time.time() - t0), "s", flush=True)
else:
    f = {"external": "external.py", "transfer": "cgt.py", "native": "cgt.py", "robust": "robust_eval.py"}[MODE]; s = open(f, encoding="utf-8").read(); trunc = "src[:src.index('os.makedirs(\"results/oof\"')]"
    s = sub(s, (f"exec({trunc})", f"exec({trunc}); exec(L4)", 1)); sys.argv = [f, MODE, str(S)] if f == "cgt.py" else [f, str(S)]
    if MODE == "external": s = sub(s, ("gid = {}; [gid", "MAXLEN = 4096; gid = {}; [gid", 1), ("lut[L]", "lut[L4]", 1), ('for k in ("cnn", "gnn", "hyb"):', 'for k in ("cnn",):', 1), ("results/external.json", "results/external4k.json", 1))
    if f == "cgt.py":
        s = sub(s, ("from common import *; from keyword_rule", "from common import *; MAXLEN = 4096; from keyword_rule", 1), ("lut[L]", "lut[L4]", 1), ('for k in ("cnn", "gnn", "hyb"):', 'for k in ("cnn",):', 2), ('for k in ("lr", "cnn", "gnn", "hyb")}', 'for k in ("lr", "cnn")}', 1), ('f"results/cgt_{MODE}_{S}.json"', 'f"results/cgt4k_{MODE}_{S}.json"', 1), ('results/oof/cgt_native_', 'results/oof/cgt4k_native_', 1))
    if MODE == "robust": s = sub(s, ("from common import *; from keyword_rule", "from common import *; MAXLEN = 4096; from keyword_rule", 1), ("lut[L]", "lut[L4]", 1), ('for m in ("cnn", "gnn", "hyb"):', 'for m in ("cnn",):', 1), ('for m in ("keyword", "cnn", "gnn", "hyb")}', 'for m in ("keyword", "cnn")}', 1), ("results/robust_{S}.json", "results/robust4k_{S}.json", 1))
    exec(compile(s, f, "exec"))
