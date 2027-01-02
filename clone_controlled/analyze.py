"""Aggregates results/oof -> results/summary.json, LaTeX rows, and figures."""
import glob, json, os, pickle, re, numpy as np
from sklearn.metrics import precision_recall_fscore_support as prf, accuracy_score
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import CLASSES
M = np.load("data/meta.npz"); y, g = M["y"], M["g8"]; N = 5
R = {}
for f in sorted(glob.glob("results/oof/*_[0-9]_*.npy")):
    p, s, c = re.match(r"(\w+?)_(\d)_(.+)\.npy", os.path.basename(f)).groups()
    if c != "fold": R.setdefault((p, c), {})[int(s)] = np.load(f)
K = np.load("results/oof/keyword.npy")
def met(P): q = prf(y, P.argmax(1), labels=range(4), zero_division=0); return dict(acc=accuracy_score(y, P.argmax(1)), macro=q[2].mean(), P=q[0], R=q[1], F1=q[2])
out = {}
for (p, c), d in R.items():
    m = [met(P) for P in d.values()]; out[f"{p}/{c}"] = dict(seeds=len(m), acc=[np.mean([x["acc"] for x in m]), np.std([x["acc"] for x in m], ddof=1)], macro=[np.mean([x["macro"] for x in m]), np.std([x["macro"] for x in m], ddof=1)], F1=np.mean([x["F1"] for x in m], 0).tolist(), P=np.mean([x["P"] for x in m], 0).tolist(), R=np.mean([x["R"] for x in m], 0).tolist())
kwm = met(K); k = kwm; out["keyword"] = dict(acc=[k["acc"], 0], macro=[k["macro"], 0], F1=k["F1"].tolist())
# paired cluster bootstrap of macro-F1 differences (resample clone clusters; average over partition seeds)
def cm(P): a = np.zeros((g.max() + 1, 4, 4)); np.add.at(a, (g, y, P.argmax(1)), 1); return a
def mf(C): t = np.diagonal(C, axis1=-2, axis2=-1); return (2 * t / np.maximum(C.sum(-1) + C.sum(-2), 1)).mean(-1)
rng = np.random.default_rng(0); n = g.max() + 1; W = rng.multinomial(n, np.ones(n) / n, size=2000)
def boot(ds): return np.mean([mf(np.tensordot(W, cm(P), 1)) for P in ds], 0)
B = {k: boot(d.values()) for k, d in R.items()}; B[("kw", "kw")] = boot([K]); dif = {}
def D(a, b):
    if a in B and b in B: x = B[a] - B[b]; dif["/".join(a) + " - " + "/".join(b)] = [round(float(v), 4) for v in (x.mean(), *np.percentile(x, [2.5, 97.5]))]
for c in ("lr", "cnn-sup", "gnn-sup", "hyb-sup"): D(("disjoint", c), ("random", c)); D(("disjoint", c), ("randomclean", c)); D(("disjoint", c), ("kw", "kw"))
D(("disjoint", "hyb-sup"), ("disjoint", "gnn-sup")); D(("disjoint", "hyb-sup"), ("disjoint", "cnn-sup")); D(("disjoint", "cnn-mt+pl"), ("disjoint", "cnn-sup"))
ABL = ["abl-" + a for a in ("gnn-noedge", "gnn-nosem", "gnn-type", "gnn-L", "gnn-LS", "gnn-LSC", "bag", "cnn4k", "lrfull", "hyb4k")]
for c in ABL: D(("disjoint", c), ("disjoint", "gnn-sup"))
D(("disjoint", "abl-cnn4k"), ("disjoint", "cnn-sup"))
for c in ("cnn4k", "lrfull"): D(("disjoint", "abl-" + c), ("randomclean", "abl-" + c)); D(("disjoint", "abl-" + c), ("kw", "kw"))
for c in ("codebert", "codebertwin", "graphcodebert"): D(("disjoint", c), ("kw", "kw")); D(("disjoint", c), ("disjoint", "gnn-sup")); D(("disjoint", c), ("randomclean", c))
for c in ("hyb-pl", "hyb-mt", "hyb-mt+pl"): D(("disjoint", c), ("disjoint", "hyb-sup"))
P_ = "abl-phyb4k"; D(("disjoint", P_), ("kw", "kw")); D(("disjoint", P_), ("disjoint", "gnn-sup")); D(("disjoint", P_), ("disjoint", "abl-hyb4k")); D(("disjoint", P_), ("disjoint", "abl-cnn4k")); D(("disjoint", P_), ("randomclean", P_)); D(("disjoint", "abl-hyb4k"), ("randomclean", "abl-hyb4k")); D(("disjoint", "codebertwin"), ("disjoint", "codebert")); D(("disjoint", "abl-hyb4k"), ("disjoint", "hyb-sup"))
for c in ("abl-hyb4k", "abl-pcnn4k", "abl-pgnn"): D(("disjoint", c), ("disjoint", P_))
# selective triage on out-of-fold hybrid scores
H = R[("disjoint", "hyb-sup")]; tri = []
for t in (0, .5, .7, .8, .9, .95, .99):
    r = [(float((P.max(1) < t).mean()), float((P.argmax(1) == y)[P.max(1) >= t].mean())) for P in H.values()]; tri.append([t, *np.mean(r, 0).tolist()])
cf = pickle.load(open("data/cfg_labeled.pkl", "rb")); ok = np.array(["err" not in cf[i] for i in range(len(y))]); sub = {}
for c in ("cnn-sup", "gnn-sup", "hyb-sup"): sub[c] = {n: float(np.mean([prf(y[m], P[m].argmax(1), labels=range(4), average="macro", zero_division=0)[2] for P in R[("disjoint", c)].values()])) for n, m in (("compiled", ok), ("all", ok | True))}
h2 = lambda i, s: "err" not in cf[i] and any(x.startswith(s) for x in cf[i]["hits"]); sl = {}
for c, s in (("RE", "reentrancy"), ("DE", ("controlled-delegatecall", "delegatecall")), ("TP", "timestamp")):
    p = np.array([h2(i, s) for i in range(len(y))])[ok]; t = (y == CLASSES.index(c))[ok]; tp = (p & t).sum(); sl[c] = [float(tp / p.sum()), float(tp / t.sum()), float(2 * tp / (p.sum() + t.sum()))]
json.dump(dict(models=out, diffs=dif, triage=tri, compiled_subset=sub, slither=sl), open("results/summary.json", "w"), indent=1, default=float)
for k, v in out.items(): print(f"{k:22} acc {100*v['acc'][0]:.1f}+-{100*v['acc'][1]:.1f} macro {100*v['macro'][0]:.1f}+-{100*v['macro'][1]:.1f} F1", [round(100 * x, 1) for x in v["F1"]])
print(json.dumps(dif, indent=0)); print(tri); print(sub); print(sl)
os.makedirs("../figures", exist_ok=True); plt.rcParams.update({"font.size": 8, "font.family": "serif", "pdf.fonttype": 42})
c = ["lr", "abl-lrfull", "cnn-sup", "abl-cnn4k", "gnn-sup"]; f, a = plt.subplots(figsize=(3.5, 2.3)); x = np.arange(len(c))
for o, p, col, lab in ((-.2, "randomclean", "#b0b0b0", "Random folds"), (.2, "disjoint", "#1f5fa8", "Clone-disjoint folds")): a.bar(x + o, [100 * out[f"{p}/{m}"]["macro"][0] for m in c], .38, yerr=[100 * out[f"{p}/{m}"]["macro"][1] for m in c], color=col, label=lab, capsize=2, error_kw=dict(lw=.7))
a.axhline(100 * kwm["macro"], color="#c0392b", ls="--", lw=1, label="Keyword rule (untrained)"); a.set_xticks(x, ["LR\n512", "LR\nall", "CNN\n512", "CNN\n4,096", "CFG-GNN\ngraph"]); a.set_ylabel("Macro-F1 (%)"); a.set_ylim(0, 135); a.set_yticks(range(0, 101, 20)); a.legend(fontsize=6.5, frameon=False, loc="upper left"); a.spines[["top", "right"]].set_visible(False); f.tight_layout(); f.savefig("../figures/fig_leakage.pdf"); f.savefig("results/fig_leakage.png", dpi=200)
f, a = plt.subplots(figsize=(3.5, 2.1)); t = np.linspace(.3, .999, 200)
z = np.array([[((P.max(1) < u).mean(), (P.argmax(1) == y)[P.max(1) >= u].mean()) for u in t] for P in H.values()]).mean(0) * 100
a.plot(z[:, 0], z[:, 1], color="#1f5fa8", lw=1.6); a.set_xlabel("Contracts routed to manual review (%)"); a.set_ylabel("Label agreement on\nauto-triaged contracts (%)"); a.grid(lw=.3); a.spines[["top", "right"]].set_visible(False); f.tight_layout(); f.savefig("../figures/fig_triage.pdf"); f.savefig("results/fig_triage.png", dpi=200)
# LaTeX macros
ex = json.load(open("results/external.json")); au = json.load(open("results/dataset_audit.json")); L = []
word = dict(lr="Lr", **{"cnn-sup": "Cnn", "gnn-sup": "Gnn", "hyb-sup": "Hyb", "hyb-pl": "HybPl", "hyb-mt": "HybMt", "hyb-mt+pl": "HybMtPl", "cnn-mt+pl": "CnnMtPl", "codebert": "Cb", "codebertwin": "CbW", "abl-lrfull": "LrFk", "abl-hyb4k": "HybFk", "abl-phyb4k": "Prop", "abl-pcnn4k": "PCnnFk", "abl-pgnn": "PGnn", "graphcodebert": "Gcb", "abl-gnn-noedge": "AbNoE", "abl-gnn-nosem": "AbNoS", "abl-gnn-type": "AbTy", "abl-gnn-L": "AbL", "abl-gnn-LS": "AbLS", "abl-gnn-LSC": "AbLSC", "abl-bag": "AbBag", "abl-cnn4k": "CnnFk"}); pw = dict(random="R", randomclean="C", disjoint="D")
def mac(n, v): L.append(r"\newcommand{\%s}{%s}" % (n, v))
for (p, c) in R:
    if c not in word: continue
    o = out[f"{p}/{c}"]; w = pw[p] + word[c]; mac(w + "Acc", "%.1f" % (100 * o["acc"][0])); mac(w + "F", "%.1f" % (100 * o["macro"][0])); mac(w + "Sd", "%.1f" % (100 * o["macro"][1]))
    for i, cl in enumerate(CLASSES): mac(w + cl, "%.1f" % (100 * o["F1"][i]))
mac("KwAcc", "%.1f" % (100 * kwm["acc"])); mac("KwF", "%.1f" % (100 * kwm["macro"])); [mac("Kw" + cl, "%.1f" % (100 * kwm["F1"][i])) for i, cl in enumerate(CLASSES)]
inv = {v: k for k, v in {}.items()}
for key, v in dif.items():
    a, b = key.split(" - "); f_ = lambda s: "Kw" if s == "kw/kw" else pw[s.split("/")[0]] + word[s.split("/")[1]]
    mac("d" + f_(a) + "v" + f_(b), "$%+.1f$ [$%+.1f$, $%+.1f$]" % tuple(100 * x for x in v))
for m_, w in (("Keyword rule", "Kw"), ("Slither", "Sl"), ("cnn", "Cnn"), ("gnn", "Gnn"), ("hyb", "Hyb")):
    for a_, s_ in (("recall_RE", "RE"), ("recall_OF", "OF"), ("recall_TP", "TP"), ("unchecked_call_predicted_RE", "UC")): mac("x" + w + s_, "%.1f" % (100 * ex["models"][m_][a_][0]))
for t_, w in ((.8, "A"), (.9, "B"), (.95, "C"), (.99, "D")): r_ = [q for q in tri if q[0] == t_][0]; mac("tri" + w + "Rev", "%.1f" % (100 * r_[1])); mac("tri" + w + "Agr", "%.1f" % (100 * r_[2]))
for c_ in sub: mac("cmp" + word[c_], "%.1f" % (100 * sub[c_]["compiled"]))
for c_ in sl: mac("sl" + c_ + "P", "%.1f" % (100 * sl[c_][0])); mac("sl" + c_ + "R", "%.1f" % (100 * sl[c_][1])); mac("sl" + c_ + "F", "%.1f" % (100 * sl[c_][2]))
for m_, w in (("cnn", "Cnn"), ("gnn", "Gnn"), ("hyb", "Hyb")): i_ = ex["inference"][m_]; mac("lat" + w, "%.1f" % i_["cpu_ms"]); mac("par" + w, "%.2f" % (i_["params"] / 1e6))
cu = pickle.load(open("data/cfg_unlabeled.pkl", "rb")); mac("Nucfg", f"{sum(chr(101)+chr(114)*2 not in r and len(r.get(chr(88), [])) > 0 for r in cu.values()):,}"); mac("NucfgTried", f"{len(cu):,}")
for n_, f_ in (("lb", "besu"), ("lp", "purechain"), ("lq", "purechain_besu")):
    q_ = json.load(open(f"results/ledger_{f_}.json")); mac(n_ + "Rtt", "%.0f" % (1e3 * q_["rtt_s"]["median"])); mac(n_ + "W", "%.2f" % q_["write_s"]["median"]); mac(n_ + "Wp", "%.2f" % q_["write_s"]["p95"]); mac(n_ + "V", "%.0f" % (1e3 * q_["verify_s"]["median"])); mac(n_ + "Gas", f"{q_['gas']['median']:,.0f}")
    if f_ == "besu": mac("lbStore", "%.1f" % (q_["storage_bytes_per_record"] / 1e3)); mac("lbStoreM", "%.1f" % (q_["storage_bytes_per_record"] / 1e3)); mac("lbMaxSub", "%.0f" % q_["load"][-1]["achieved_submit"]); mac("lbLoadRows", " ".join("%d & %.0f & %.0f & %.2f / %.2f\\\\" % (x["offered"], x["achieved_submit"], x["committed_tps"], x["latency_s"]["median"], x["latency_s"]["p95"]) for x in q_["load"]))
rows = []
def edge(b):
    o = []
    for i, k in enumerate((1, 2, 4)):
        q = [json.load(open(f))[i] for f in sorted(glob.glob("results/gwfull_[0-9].json"))] if b == "ws" else [json.load(open(f)) for f in sorted(glob.glob(f"results/edge/full_{b}_r[0-9]_{k}.json"))]
        if not q: q = [json.load(open("results/gateway_r1.json"))[i] if b == "ws" else json.load(open(f"results/edge/out_{b}_r1_{k}.json"))]; print("OLD MODEL USED for", b, k)
        d = {a: float(np.mean([x[a] for x in q])) if isinstance(q[0][a], float) else q[0][a] for a in q[0]}; d["reps"] = len(q); d["tput_sd"] = float(np.std([x["throughput_per_min"] for x in q], ddof=1)) if len(q) > 1 else 0; d["temp_max"] = max(x.get("temp_max", 0) for x in q); o.append(d)
    return o
gw = edge("ws")
for nm, L_ in (("Workstation", gw), ("Jetson Orin Nano", edge("jetson")), ("Raspberry Pi 5", edge("rpi5"))):
    for n_, x in enumerate(L_): rows.append(" & ".join([nm if n_ == 0 else "", str(x["workers"]), str(x["n"]), "%.0f" % x["throughput_per_min"] + ("$\\pm$%.0f" % x["tput_sd"] if x.get("tput_sd") else ""), "%.2f" % x["total_median"], "%.2f" % x["total_p95"], "%.2f" % x["cfg_median"], "%.1f" % (1e3 * x["infer_median"]), "%.0f" % (1e3 * x["sign_median"]), "%.2f" % x["commit_median"], "%.0f" % x["peak_worker_MB"], "%.1f" % x["power_W"] if "power_W" in x else "--", "%.1f" % x["J_per_contract"] if "power_W" in x else "--"]) + r"\\")
mac("gwRows", " ".join(rows)); mac("gwTputD", "%.0f" % gw[-1]["throughput_per_min"]); J_ = edge("jetson")[-1]
for n_, v_ in (("Tput", "%.0f" % J_["throughput_per_min"]), ("Reps", J_["reps"]), ("Pow", "%.1f" % J_["power_W"]), ("Idle", "%.1f" % J_["power_idle_W"]), ("Inf", "%.0f" % (1e3 * J_["infer_median"])), ("Rtt", "%.0f" % J_["rtt_ms"])): mac("jet" + n_, v_)
R_ = edge("rpi5")[-1]; mac("rpiTput", "%.0f" % R_["throughput_per_min"]); mac("rpiInf", "%.0f" % (1e3 * R_["infer_median"])); mac("rpiRtt", "%.0f" % R_["rtt_ms"]); mac("rpiTemp", "%.0f" % R_["temp_max"])
open("../numbers.tex", "w").write("% generated by experiments/analyze.py - do not edit\n" + "\n".join(L) + "\n"); print(len(L), "macros")
