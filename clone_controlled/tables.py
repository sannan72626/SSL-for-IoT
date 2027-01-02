"""Second results file for the paper and the supplement: results/*.json -> ../numbers2.tex. Missing results are written as '??' so that they cannot be overlooked."""
import glob, json, os, re, numpy as np
from common import CLASSES; L = []; mac = lambda n, v: L.append(r"\newcommand{\%s}{%s}" % (n, v)); J = lambda f: json.load(open("results/" + f)) if os.path.exists("results/" + f) else None
p1 = lambda v: "%.1f" % (100 * v)
def seeds(pat): return [json.load(open(f)) for f in sorted(glob.glob("results/" + pat))]
def ms(v): v = [100 * x for x in v]; return "%.1f" % np.mean(v) + (r"$\pm$%.1f" % np.std(v, ddof=1) if len(v) > 1 else "")
# published tools
T = J("static_tools.json"); rows = []
for t, d in sorted(T["tools"].items()): rows.append(" & ".join([t.capitalize(), f"{d['analyzed']:,}"] + [(p1(d[c]["precision"]) + " / " + p1(d[c]["recall"])) if d[c]["flagged"] else "--" for c in CLASSES]) + r"\\")
mac("toolRows", " ".join(rows)); mac("toolN", f"{T['matched']:,}"); [mac("unsup" + c, p1(v)) for c, v in T["label_unsupported_by_any_tool"].items()]
b = {c: max(2 * d[c]["precision"] * d[c]["recall"] / max(1e-9, d[c]["precision"] + d[c]["recall"]) for d in T["tools"].values()) for c in CLASSES}; [mac("toolBest" + c, p1(v)) for c, v in b.items()]
# independent labels
A = J("cgt_audit.json"); mac("cgtFiles", f"{A['files']:,}"); mac("cgtClusters", f"{A['clusters']:,}"); mac("cgtRemoved", A["sc4_removed"]); [mac("cgt" + k + s[:3].capitalize(), f"{v[s]:,}") for k, v in A["counts"].items() for s in ("pos", "neg", "conflicting")]
q = A["sc4_RE_label_vs_cgt"]; mac("cgtScPos", q["sc4_RE_cgt_pos"]); mac("cgtScNeg", q["sc4_RE_cgt_neg"]); mac("cgtScAll", q["sc4_RE_cgt_pos"] + q["sc4_RE_cgt_neg"]); mac("cgtScShare", p1(q["sc4_RE_cgt_neg"] / (q["sc4_RE_cgt_pos"] + q["sc4_RE_cgt_neg"])))
tr, tr4, na, na4 = (seeds(f"cgt{x}_{m}_[0-9].json") for m in ("transfer", "native") for x in ("", "4k")); K = ("precision", "recall", "fpr", "f1", "ap")
def row(nm, ds, ks=K): return nm + " & " + " & ".join(ms([d[k] for d in ds]) if ds and k in ds[0] else ("??" if not ds else "--") for k in ks) + r"\\"
B = (tr or [dict(base={})])[0]["base"]; g = lambda S_, *k: [__import__("functools").reduce(lambda a, x: a[x], k, d) for d in S_]
mac("cgtTransRows", " ".join([row("Keyword rule", [B["keyword_RE"]]), row("Slither, all reentrancy detectors", [B["slither_RE"]]), row(r"Slither, \texttt{reentrancy-eth}", [B["slither_RE_eth"]]), r"\midrule", row("CNN, 512 tokens", g(tr, "cnn")), row("CNN, 4,096 tokens", g(tr4, "cnn")), row("CFG-GNN", g(tr, "gnn")), row("Hybrid", g(tr, "hyb"))]) if tr else "")
for w, S_, k in (("Cnn", tr, "cnn"), ("CnnFk", tr4, "cnn"), ("Gnn", tr, "gnn"), ("Hyb", tr, "hyb")):
    for s in ("precision", "recall", "fpr", "f1"): mac("ct" + w + {"precision": "P", "recall": "R", "fpr": "Fpr", "f1": "F"}[s], "%.1f" % (100 * np.mean([d[k][s] for d in S_])) if S_ else "??")
for w, k in (("Kw", "keyword_RE"), ("Sl", "slither_RE"), ("SlEth", "slither_RE_eth")):
    for s in ("precision", "recall", "fpr", "f1"): mac("ct" + w + {"precision": "P", "recall": "R", "fpr": "Fpr", "f1": "F"}[s], p1(B[k][s]))
R_ = []
for j in ("RE", "OF", "UC"):
    R_ += [r"\multicolumn{6}{@{}l}{\emph{%s}}\\" % {"RE": "Reentrancy (SWC-107)", "OF": "Integer overflow or underflow (SWC-101)", "UC": "Unchecked call return value (SWC-104)"}[j]] + ([row(r"\quad " + n, g(S_, k, j)) for n, S_, k in (("TF--IDF + LR", na, "lr"), ("CNN, 512 tokens", na, "cnn"), ("CNN, 4,096 tokens", na4, "cnn"), ("CFG-GNN", na, "gnn"), ("Hybrid", na, "hyb"))] if na else [])
    for w, S_, k in (("Lr", na, "lr"), ("Cnn", na, "cnn"), ("CnnFk", na4, "cnn"), ("Gnn", na, "gnn"), ("Hyb", na, "hyb")): [mac("cn" + w + j + x, "%.1f" % (100 * np.mean(g(S_, k, j, s))) if S_ else "??") for s, x in (("precision", "P"), ("recall", "R"), ("f1", "F"), ("ap", "Ap"))]
mac("cgtNativeRows", " ".join(R_))
# evasion edits
r0, r4 = seeds("robust_[0-9].json"), seeds("robust4k_[0-9].json"); KI = ("clean", "rename", "deadcall", "deadtime", "deaddelegate")
if r0:
    mac("robN", r0[0]["n"]); mac("robRows", " ".join(n + " & " + " & ".join(ms([d[k][e]["acc"] for d in (S_[:1] if k == "keyword" else S_)]) for e in KI) + r"\\" for n, S_, k in (("Keyword rule", r0, "keyword"), ("CNN, 512 tokens", r0, "cnn"), ("CNN, 4,096 tokens", r4, "cnn"), ("CFG-GNN", r0, "gnn"), ("Hybrid", r0, "hyb")) if S_))
    for w, S_, k in (("Kw", r0, "keyword"), ("Cnn", r0, "cnn"), ("CnnFk", r4, "cnn"), ("Gnn", r0, "gnn"), ("Hyb", r0, "hyb")): [mac("rob" + w + e.capitalize(), "%.1f" % (100 * np.mean([d[k][e]["acc"] for d in S_])) if S_ else "??") for e in KI]
# calibration, per-class errors
D = J("diagnostics.json"); rows = []
for n, k, w in (("CNN (512)", "cnn-sup", "Cnn"), ("CNN (4,096)", "abl-cnn4k", "CnnFk"), ("CFG-GNN", "gnn-sup", "Gnn"), ("Sequence--graph (512)", "hyb-sup", "Hyb"), ("Sequence--graph (4,096)", "abl-hyb4k", "HybFk"), ("Proposed detector", "abl-phyb4k", "Prp")):
    if k not in D: continue
    d = D[k]; rows.append(n + " & " + " & ".join("%.1f / %.1f" % (100 * a, 100 * b_) for a, b_ in zip(d["precision"], d["recall"])) + " & %.3f & %.3f" % (d["ece"], d["ece_ts"]) + r"\\"); mac("ece" + w, "%.3f" % d["ece"]); mac("eceTs" + w, "%.3f" % d["ece_ts"])
mac("diagRows", " ".join(rows)); c = np.array(D["gnn-sup"]["conf"]); mac("confRows", " ".join(k + " & " + " & ".join("%.0f" % v for v in c[i]) + r"\\" for i, k in enumerate(CLASSES))); mac("pragmaF", p1(D["pragma_only_macroF1"][0])); [mac("safe" + k, p1(v)) for k, v in D["safemath_share"].items()]
# external test, long input
E = J("external4k.json"); [mac("xCnnFk" + w, p1(E["models"]["cnn"][a][0]) if E else "??") for a, w in (("recall_RE", "RE"), ("recall_OF", "OF"), ("recall_TP", "TP"), ("unchecked_call_predicted_RE", "UC"))]
# LLM
from sklearn.metrics import precision_recall_fscore_support as prf
Z = lambda f: [json.loads(l) for l in open(f"results/llm_{f}.jsonl")] if os.path.exists(f"results/llm_{f}.jsonl") else None; z = Z("sc4"); y = np.load("data/meta.npz")["y"]
if z and len(z) == len(y): q = np.array([CLASSES.index(r["answer"]) if r["answer"] in CLASSES else -1 for r in sorted(z, key=lambda r: r["id"])]); f = prf(y, q, labels=range(4), zero_division=0)[2]; mac("LlmF", p1(f.mean())); mac("LlmAcc", p1((q == y).mean())); [mac("Llm" + c_, p1(v)) for c_, v in zip(CLASSES, f)]; mac("LlmTrunc", p1(np.mean([r["truncated"] for r in z]))); mac("LlmSec", "%.1f" % np.median([r["s"] for r in z]))
else: [mac("Llm" + c_, "??") for c_ in ["F", "Acc", "Trunc", "Sec"] + CLASSES]
z = Z("curated"); z = z if z and len(z) == 143 else None; lo = [r for r in z or [] if "unchecked_low_level" in r["id"]]; [mac("xLlm" + w, p1(np.mean([r["answer"] == w for r in z if f"/{k}/" in r["id"]])) if z else "??") for w, k in (("RE", "reentrancy"), ("OF", "arithmetic"), ("TP", "time_manipulation"))]; mac("xLlmUC", p1(np.mean([r["answer"] == "RE" for r in lo])) if lo else "??")
z = Z("cgt"); Q = np.load("data/cgt/meta.npz"); z = z if z and len(z) == (Q["Y"][:, 0] >= 0).sum() else None
if z: v = dict(zip(map(str, Q["ids"]), Q["Y"][:, 0])); a = np.array([(r["answer"] == "yes", v[r["id"]] == 1) for r in z]); tp = (a[:, 0] & a[:, 1]).sum(); P, R = tp / a[:, 0].sum(), tp / a[:, 1].sum(); [mac("ctLlm" + k, p1(x)) for k, x in (("P", P), ("R", R), ("Fpr", (a[:, 0] & ~a[:, 1]).sum() / (~a[:, 1]).sum()), ("F", 2 * P * R / (P + R)))]
else: [mac("ctLlm" + k, "??") for k in ("P", "R", "Fpr", "F")]
# distributed ledgers
d4, d7, fa, dm, dp, fb = (J(f) for f in ("dist_4.json", "dist_7.json", "dist_fault.json", "dist_merkle.json", "dist_merkle_rpi5.json", "fabric.json")); l2 = lambda q: "%.2f / %.2f" % (q["median"], q["p95"])
if fb: fb["write_s"], fb["verify_s"] = ({k.lower(): v for k, v in fb[s].items()} for s in ("write_s", "verify_s")); [x.__setitem__("latency_s", {k.lower(): v for k, v in x["latency_s"].items()}) for x in fb["load"]]
for w, d in (("Four", d4), ("Seven", d7), ("Fab", fb)): mac("ds" + w + "W", "%.2f" % d["write_s"]["median"] if d else "??"); mac("ds" + w + "Wp", "%.2f" % d["write_s"]["p95"] if d else "??"); mac("ds" + w + "Max", "%.0f" % max(x["committed_tps"] for x in d["load"]) if d else "??")
mac("dsLoadRows", " ".join("%d & " % r + " & ".join((lambda x: "%.0f & %s" % (x["committed_tps"], l2(x["latency_s"])))(d["load"][i]) if d and i < len(d["load"]) else "-- & --" for d in (d4, d7, fb)) + r"\\" for i, r in enumerate((100, 200, 400, 800))))
for w, k in (("Four", "4"), ("Seven", "7")): mac("fa" + w + "Up", "%.2f" % fa[k]["all_up"]["median"]); mac("fa" + w + "F", "%.2f" % fa[k]["f_down"]["median"])
mac("mkJ", "%.1f" % (1e3 * dm["write_s"]["median"])); mac("mkP", "%.1f" % (1e3 * dp["write_s"]["median"])); mac("mkB", "%.0f" % dm["bytes_per_record"])
mac("mkRange", "%.3f--%.3f" % tuple(sorted((dm["write_s"]["median"], dp["write_s"]["median"]))))
NR = [("TF--IDF + LR", na, "lr"), ("CNN, 512 tokens", na, "cnn"), ("CNN, 4,096 tokens", na4, "cnn"), ("CFG-GNN", na, "gnn"), ("Hybrid", na, "hyb")]
mac("cgtNativeReRows", " ".join(row(n, g(S_, k, "RE")) for n, S_, k in NR)); fp = [np.mean(g(S_, k, "RE", "fpr")) for n, S_, k in NR[1:]]; mac("cnFprLo", p1(min(fp))); mac("cnFprHi", p1(max(fp)))
for j in ("OF", "UC"): mac("cnBest" + j, p1(max(np.mean(g(S_, k, j, "f1")) for n, S_, k in NR)))
mac("ctBestP", p1(max(np.mean(g(S_, k, "precision")) for S_, k in ((tr, "cnn"), (tr4, "cnn"), (tr, "gnn"), (tr, "hyb")))))
SU = json.load(open("results/summary.json")); q = SU["diffs"]; v = [100 * q[f"disjoint/abl-gnn-{k} - disjoint/gnn-sup"][0] for k in ("noedge", "nosem")]; mac("sAbNoE", "%.1f" % abs(v[0])); mac("aAbNoS", "%.1f" % -v[1])
ed = lambda b_: [json.load(open(f)) for f in sorted(glob.glob(f"results/edge/full_{b_}_r[0-9]_4.json")) or sorted(glob.glob(f"results/edge/out_{b_}_r[0-9]_4.json"))]; H_ = [[json.load(open(f))[-1] for f in sorted(glob.glob("results/gwfull_[0-9].json")) or sorted(glob.glob("results/gateway_r[0-9].json"))], ed("jetson"), ed("rpi5")]; a_ = lambda k, f, sc=1: [f % (sc * np.mean([x[k] for x in h])) if k in h[0] else "--" for h in H_]
rw = lambda n, c_: n + " & " + " & ".join(c_) + r"\\"
mac("gwShort", " ".join([rw("Throughput (contracts/min)", ["%.0f" % np.mean(t) + (r"$\pm$%.0f" % np.std(t, ddof=1) if len(t) > 1 else "") for t in ([x["throughput_per_min"] for x in h] for h in H_)]), rw("Latency, median (s)", a_("total_median", "%.2f")), rw("Latency, 95th pct. (s)", a_("total_p95", "%.2f")), rw(r"\quad CFG construction (s)", a_("cfg_median", "%.2f")), rw(r"\quad Inference (ms)", a_("infer_median", "%.1f", 1e3)), rw(r"\quad Signing (ms)", a_("sign_median", "%.0f", 1e3)), rw(r"\quad Confirmation (s)", a_("commit_median", "%.2f")), rw("CPU utilization (\\%)", a_("cpu_percent", "%.0f")), rw("Memory per worker (MB)", a_("peak_worker_MB", "%.0f")), rw("System memory, peak (MB)", a_("sys_mem_peak_MB", "%.0f")), rw("Board power (W)", a_("power_W", "%.1f")), rw("Energy (J/contract)", a_("J_per_contract", "%.1f")), rw(r"Peak temperature ($^\circ$C)", a_("temp_max", "%.0f"))]))
gwn = max(x["committed_tps"] for x in d4["load"]) / (np.mean([x["throughput_per_min"] for x in ed("rpi5")]) / 60); mac("nGateways", "%d" % (int(gwn / 50) * 50))
open("../numbers2.tex", "w", newline="\n").write("% generated by experiments/tables.py - do not edit\n" + "\n".join(L) + "\n"); s = "\n".join(L); print(len(L), "macros;", s.count("??"), "missing"); assert not re.search(r"newcommand\{\\\w*\d", s); n = re.findall(r"newcommand\{\\(\w+)\}", s); assert len(n) == len(set(n)), [x for x in n if n.count(x) > 1]
o0 = open("../numbers.tex").read(); miss = [w + k for w in ("DCb", "DGcb", "DCbW") for k in ("F", "Sd", "Acc", "RE", "DE", "OF", "TP") if "{\\" + w + k + "}" not in o0]; mm = ["dD%sv%s" % (a, b_) for a in ("Cb", "Gcb", "CbW") for b_ in ("Kw", "DGnn") if "{\\dD%sv%s}" % (a, b_) not in o0]
open("../numbers2.tex", "a", newline="\n").write("".join(r"\newcommand{\%s}{??}" % k + "\n" for k in miss + mm)); print("missing model numbers:", len(miss + mm))
o = set(re.findall(r"newcommand\{\\(\w+)\}", open("../numbers.tex").read())); assert not o & set(n), o & set(n)
