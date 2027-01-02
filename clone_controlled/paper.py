"""Numbers and figures of the proposed detector: results/* -> ../numbers3.tex, ../figures/{fig_length,fig_pr,fig_load,fig_leakage,fig_triage}.pdf. Run after analyze.py, diagnostics.py, and tables.py.
Missing results are written as '??' so that they cannot be overlooked."""
import glob, json, os, pickle, re, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import *; L = {}
def mac(n, v): assert n not in L, n; L[n] = str(v) + (r"\\" if v == "??" and ("Rows" in n or n in ("confProp", "cgtNaAll")) else "")
def seeds(p): return [json.load(open(f)) for f in sorted(glob.glob("results/" + p))]
def js(f): return json.load(open("results/" + f)) if os.path.exists("results/" + f) else None
p1 = lambda v: "%.1f" % (100 * v)
def ms(v): v = [100 * x for x in v]; return "%.1f" % np.mean(v) + (r"$\pm$%.1f" % np.std(v, ddof=1) if len(v) > 1 else "") if v else "??"
code, y = load_labeled(); y = np.array(y); n = np.array([len(lex(c)) for c in code]); mac("covFk", p1((n <= 4096).mean())); mac("covSh", p1((n <= 512).mean()))
q = js("prune_stats.json")["labeled"]; mac("prDefs", f"{q['definitions']:,}"); mac("prN", q["pruned"]); mac("prShare", p1(q["pruned"] / q["total"])); mac("parProp", "1.64")
OOF = lambda m, p="disjoint": [np.load(f) for f in sorted(glob.glob(f"results/oof/{p}_[0-9]_{m}.npy"))]
acc = lambda m, k: float(np.mean([(P.argmax(1) == y)[k].mean() for P in OOF(m)])) if OOF(m) else float("nan")
# accuracy by length
B = [(0, 512), (512, 1024), (1024, 2048), (2048, 4096), (4096, 10**9)]; lab = ["≤512", "513–\n1,024", "1,025–\n2,048", "2,049–\n4,096", ">4,096"]; bins = [(n > a) & (n <= b) for a, b in B]
mac("lenShort", "%.0f" % (100 * acc("cnn-sup", n <= 1024))); mac("lenMid", "%.0f" % (100 * acc("cnn-sup", (n > 1024) & (n <= 4096)))); mac("lenFk", "%d" % int(100 * min(acc("abl-cnn4k", b) for b in bins[:4])))
plt.rcParams.update({"font.size": 8, "font.family": "serif", "pdf.fonttype": 42, "axes.linewidth": .6}); BL, OR, GR, GY = "#257de0", "#f47230", "#00b894", "#7a7a7a"
def fin(f, *ax, name):
    for a in ax: a.spines[["top", "right"]].set_visible(False); a.grid(axis="y", lw=.3, color="#dddddd"); a.set_axisbelow(True)
    f.tight_layout(pad=.4); f.savefig(f"../figures/{name}.pdf"); f.savefig(f"results/{name}.png", dpi=200); plt.close(f)
f, a = plt.subplots(figsize=(3.5, 2.1)); x = np.arange(5)
for m, c, s, l in (("cnn-sup", GY, "s--", "CNN, 512 tokens"), ("abl-cnn4k", OR, "^-.", "CNN, 4,096 tokens"), ("gnn-sup", GR, "D:", "CFG-GNN"), ("abl-phyb4k", BL, "o-", "Proposed")): a.plot(x, [100 * acc(m, b) for b in bins], s, color=c, lw=1.6, ms=4.5, label=l)
a.set_xticks(x, [f"{t}\n({b.sum()})" for t, b in zip([l.replace("\n", "") for l in lab], bins)], fontsize=6.5); a.set_xlabel("Tokens per contract (number of contracts)"); a.set_ylabel("Accuracy (%)"); a.set_ylim(55, 101); a.legend(fontsize=6.5, frameon=False, loc="lower left"); fin(f, a, name="fig_length")
# clone effect
S = js("summary.json"); M = S["models"]; c = [("lr", "LR\n512"), ("cnn-sup", "CNN\n512"), ("abl-lrfull", "LR\nall"), ("abl-cnn4k", "CNN\n4,096"), ("gnn-sup", "CFG-\nGNN"), ("abl-phyb4k", "Pro-\nposed")]; f, a = plt.subplots(figsize=(3.5, 2.2)); x = np.arange(len(c)); g = lambda p, m, i: 100 * M.get(f"{p}/{m}", {"macro": [np.nan, np.nan]})["macro"][i]
for o, p, col, h, l in ((-.2, "randomclean", "#b8b8b8", "", "Random folds"), (.2, "disjoint", BL, "", "Clone-disjoint folds")): a.bar(x + o, [g(p, m, 0) for m, _ in c], .37, yerr=[g(p, m, 1) for m, _ in c], color=col, hatch=h, label=l, capsize=2, error_kw=dict(lw=.7))
a.axhline(100 * M["keyword"]["macro"][0], color="#b03020", ls="--", lw=1, label="Keyword rule"); a.set_xticks(x, [t for _, t in c], fontsize=7); a.set_ylabel("Macro-F1 (%)"); a.set_ylim(0, 128); a.set_yticks(range(0, 101, 20)); a.legend(fontsize=6.5, frameon=False, loc="upper left", ncol=2, columnspacing=1); fin(f, a, name="fig_leakage")
# calibration, triage, confusion
D = js("diagnostics.json"); d = D.get("abl-phyb4k"); mac("eceProp", "%.3f" % d["ece"] if d else "??"); cf = pickle.load(open("data/cfg2_labeled.pkl", "rb")); ok = np.array(["err" not in cf[i] and len(cf[i].get("X", [])) > 0 for i in range(len(y))]); H = OOF("abl-phyb4k")
def tri(t, P): k = (P.max(1) >= t) & ok; return 1 - k.mean(), (P.argmax(1) == y)[k].mean()
if H:
    r = np.mean([tri(.9, P) for P in H], 0); mac("triPRev", p1(r[0])); mac("triPAgr", p1(r[1])); z = np.array([[tri(t, P) for t in np.linspace(.3, .999, 200)] for P in H]).mean(0) * 100
    f, a = plt.subplots(figsize=(3.5, 2.1)); a.plot(z[:, 0], z[:, 1], color=BL, lw=1.8); a.plot(100 * r[0], 100 * r[1], "o", color=BL, ms=6, mec="w"); a.annotate(r"$\tau=0.9$", (100 * r[0], 100 * r[1]), xytext=(6, -10), textcoords="offset points"); a.set_xlabel("Contracts sent to manual review (%)"); a.set_ylabel("Agreement with labels on\nreported findings (%)"); fin(f, a, name="fig_triage")
    C = np.array(d["conf"]); mac("confProp", " ".join(k + " & " + " & ".join("%.0f" % v for v in C[i]) + " & %.1f" % (100 * C[i, i] / C[i].sum()) + r"\\" for i, k in enumerate(CLASSES)))
    a_ = np.array([P.argmax(1) != y for P in H]); allw = a_.all(0); print("always wrong", allw.sum(), np.bincount(y[allw], minlength=4), "longer than 4096:", (n[allw] > 4096).sum(), "no CFG:", (~ok[allw]).sum()); print("errors per seed", a_.sum(1), "share >4096", [(n[e] > 4096).mean().round(2) for e in a_], "no CFG", [(~ok[e]).mean().round(2) for e in a_], "err rate no CFG", a_[:, ~ok].mean().round(3), "RE always wrong w/o call", sum("call" not in lex(code[i]) for i in np.where(allw & (y == 0))[0]))
else: [mac(k, "??") for k in ("triPRev", "triPAgr", "confProp")]
# CGT
tr, tr4, na, na4, ft, fn = (seeds(p + "_[0-9].json") for p in ("cgt_transfer", "cgt4k_transfer", "cgt_native", "cgt4k_native", "full_transfer", "full_native")); K = ("precision", "recall", "fpr", "f1", "ap"); G = lambda S_, *k: [__import__("functools").reduce(lambda a, b: a[b], k, d) for d in S_]
row = lambda nm, ds, b="": nm + " & " + " & ".join(ms([d[k] for d in ds if k in d]) if ds and k in ds[0] else ("--" if ds else "??") for k in K) + r"\\"
Bs = tr[0]["base"]; mac("cgtRuleRows", " ".join([row("Keyword rule", [Bs["keyword_RE"]]), row("Slither, all reentrancy", [Bs["slither_RE"]]), row(r"Slither, \texttt{reentrancy-eth}", [Bs["slither_RE_eth"]])]))
T = [("CNN, 512 tokens", tr, "cnn"), ("CNN, 4,096 tokens", tr4, "cnn"), ("CFG-GNN", tr, "gnn"), ("Sequence--graph, 512", tr, "hyb"), ("Sequence--graph, 4,096", ft, "hyb4k"), (r"\textbf{Proposed detector}", ft, "phyb4k")]; mac("cgtTrRows", " ".join(row(a, G(s, k)) for a, s, k in T))
NA = [("TF--IDF + LR, 512", na, "lr"), ("CNN, 512 tokens", na, "cnn"), ("CNN, 4,096 tokens", na4, "cnn"), ("CFG-GNN", na, "gnn"), ("Sequence--graph, 512", na, "hyb"), ("Sequence--graph, 4,096", fn, "hyb4k"), (r"\textbf{Proposed detector}", fn, "phyb4k")]; mac("cgtNaRows", " ".join(row(a, G(s, k, "RE")) for a, s, k in NA))
mac("cgtNaAll", " ".join(r"\multicolumn{6}{@{}l}{\emph{%s}}\\ " % t + " ".join(row(r"\quad " + a, G(s, k, j)) for a, s, k in NA) for j, t in (("RE", "Reentrancy (SWC-107)"), ("OF", "Integer overflow or underflow (SWC-101)"), ("UC", "Unchecked call return value (SWC-104)"))))
av = lambda s, *k: p1(np.mean(G(s, *k))) if s else "??"
for w, k in (("P", "precision"), ("R", "recall"), ("Fpr", "fpr"), ("F", "f1"), ("Ap", "ap")): mac("cpT" + w, av(ft, "phyb4k", k)); mac("cpNRE" + w, av(fn, "phyb4k", "RE", k)); mac("cpTH" + w, av(ft, "hyb4k", k)); mac("cpNHRE" + w, av(fn, "hyb4k", "RE", k))
mac("cpNOFF", av(fn, "phyb4k", "OF", "f1")); mac("cpNUCF", av(fn, "phyb4k", "UC", "f1"))
Y = np.load("data/cgt/meta.npz")["Y"][:, 0]; m = Y >= 0; t = Y[m] == 1; gr = np.linspace(.02, 1, 99)
def pr(s): o = np.argsort(-s, kind="stable"); k = np.cumsum(t[o]); P = k / np.arange(1, len(k) + 1); R = k / t.sum(); return np.array([P[R >= u - 1e-9].max() for u in gr])
f, a = plt.subplots(figsize=(3.5, 2.4))
for w, l, c, ls in (("native", "Proposed, trained with negatives", BL, "-"), ("transfer", "Proposed, trained on SC_4label", OR, "--")):
    z = [np.load(x)["phyb4k"][m, 0] for x in sorted(glob.glob(f"results/oof/full_{w}_[0-9].npz"))]
    if z: a.plot(100 * gr, 100 * np.mean([pr(s) for s in z], 0), ls, color=c, lw=1.8, label=l)
t2 = open("../numbers2.tex").read(); num = lambda k: float(re.search(r"\{\\%s\}\{([\d.]+)\}" % k, t2).group(1))
for l, k, mk, off, ha in (("Keyword rule", "ctKw", "s", (-6, -10), "right"), ("Slither, all", "ctSl", "^", (6, -3), "left"), ("Slither, eth", "ctSlEth", "D", (6, -3), "left"), ("Qwen2.5-Coder", "ctLlm", "o", (-6, -3), "right")): u = (num(k + "R"), num(k + "P")); a.plot(*u, mk, color="#333333", mfc="w", ms=5); a.annotate(l, u, xytext=off, textcoords="offset points", ha=ha, fontsize=6.5)
a.set_xlabel("Recall (%)"); a.set_ylabel("Precision (%)"); a.set_xlim(0, 101); a.set_ylim(0, 102); a.legend(fontsize=6.5, frameon=False, loc="lower left"); fin(f, a, name="fig_pr")
# edits
R = seeds("full_robust_[0-9].json"); E = ("clean", "rename", "deadcall", "deadtime", "deaddelegate", "livetime")
if R:
    mac("frN", R[0]["n"]); V = lambda k, e: [d["models"][k][e]["acc"] for d in (R[:1] if "keyword" in k else R)]; F = [("Keyword rule", "keyword"), ("CNN, 4,096 tokens", "cnn4k"), ("CFG-GNN", "gnn"), ("Sequence--graph", "hyb4k")]
    mac("frRows", r"\midrule ".join(" ".join(f"{a} & {b} & " + " & ".join(ms(V(k, e)) for e in E) + r"\\" for a, b, k in ((nm, "no", k), (r"\quad proposed detector" if k == "hyb4k" else "", "yes", "pkeyword" if k == "keyword" else "p" + k))) for nm, k in [(x, {"cnn4k": "cnn4k"}.get(k, k)) for x, k in F]))
    for w, k in (("HybFk", "hyb4k"), ("Prop", "phyb4k"), ("PKw", "pkeyword")): [mac("fr" + w + e.capitalize(), p1(np.mean(V(k, e)))) for e in E]
else: [mac(k, "??") for k in ("frN", "frRows", "frHybFkClean", "frHybFkDeadtime", "frPropClean", "frPropLivetime")]
# re-execution on three hosts
Q = [js("edge/full_jetson_r1_4.json"), js("edge/full_rpi5_r1_4.json"), js("gwfull_probs_1.json")]
if all(Q): Q = [q.get("probs", q) for q in Q]; I = [i for i in Q[0] if all(i in q and sum(q[i]) > 0 for q in Q)]; A = np.array([[q[i] for i in I] for q in Q]); assert (A.argmax(2) == A.argmax(2)[0]).all(); mac("reN", len(I)); v = float((A.max(0) - A.min(0)).max()); e_ = int(np.floor(np.log10(v))); mac("reMax", r"$%.1f\times10^{%d}$" % (v / 10**e_, e_)); print("decision agreement", ((A.max(2) >= .9) == (A.max(2) >= .9)[0]).all())
else: mac("reN", "??"); mac("reMax", "??")
ed = lambda b: [json.load(open(f)) for f in sorted(glob.glob(f"results/edge/full_{b}_r[0-9]_4.json"))]
for b, w in (("jetson", "Jet"), ("rpi5", "Pi")): d = ed(b); mac("gwInf" + w, "%.0f" % (1e3 * np.mean([x["infer_median"] for x in d])) if d else "??"); mac("gwDec" + w, "%.1f" % np.mean([x["cfg_median"] + x["infer_median"] + x["sign_median"] for x in d]) if d else "??")
# ledger load
f, (a, b) = plt.subplots(1, 2, figsize=(3.5, 1.9))
for fn_, l, c, s in (("dist_4.json", "Besu, $N=4$", BL, "o-"), ("dist_7.json", "Besu, $N=7$", OR, "^--"), ("fabric.json", "Fabric, $N=4$", GR, "D:")):
    q = js(fn_)["load"]; o = [v["offered"] for v in q]; a.plot(o, [v["committed_tps"] for v in q], s, color=c, lw=1.5, ms=4, label=l); b.plot(o, [v["latency_s"].get("median", v["latency_s"].get("Median")) for v in q], s, color=c, lw=1.5, ms=4)
a.plot([0, 800], [0, 800], ":", color="#555555", lw=.8); a.set_xlabel("Offered (records/s)"); b.set_xlabel("Offered (records/s)"); a.set_ylabel("Committed (records/s)"); b.set_ylabel("Median latency (s)"); b.set_ylim(0); a.set_ylim(0); [(x.set_xlim(0, 850), x.set_xticks([0, 400, 800])) for x in (a, b)]; b.yaxis.label.set_size(8); a.yaxis.label.set_size(8); a.legend(fontsize=6, frameon=False, loc="upper left"); fin(f, a, b, name="fig_load")
open("../numbers3.tex", "w", newline="\n", encoding="utf-8").write("% generated by experiments/paper.py - do not edit\n" + "\n".join(r"\newcommand{\%s}{%s}" % kv for kv in L.items()) + "\n")
old = set(re.findall(r"newcommand\{\\(\w+)\}", open("../numbers.tex").read() + t2)); assert not old & set(L), old & set(L); print(len(L), "macros;", sum("??" in v for v in L.values()), "missing:", [k for k, v in L.items() if "??" in v])
