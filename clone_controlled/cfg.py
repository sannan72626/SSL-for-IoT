"""Slither pass: contract CFG + detector findings. usage: cfg.py labeled|unlabeled N"""
import sys, os, re, pickle, tempfile, time, logging, json, zipfile
from multiprocessing import Pool
import numpy as np
from common import *
logging.disable(logging.CRITICAL)
HAVE = sorted((tuple(map(int, d.split("."))) for d in os.listdir("solc") if os.path.exists(f"solc/{d}/solc.exe")))
def candidates(code):
    m = re.search(r"pragma\s+solidity\s*([^;]+);", _strip(code)); s = m.group(1).replace(" ", "") if m else "^0.4.0"
    vs = [tuple(map(int, v)) for v in re.findall(r"(\d+)\.(\d+)\.(\d+)", s)] or [(0, 4, 0)]
    lo = vs[0]; same = [h for h in HAVE if h[1] == lo[1]]
    if s[0].isdigit() or s[0] == "=": c = [h for h in same if h == lo]
    else: c = [h for h in reversed(same) if h >= lo]
    if len(c) > 5: c = [c[0], c[2], c[len(c)//2], c[-1]]
    return c
def _strip(c): return re.sub(r"//[^\n]*", " ", re.sub(r"/\*.*?\*/", " ", c, flags=re.S))
OPS = ["HighLevelCall", "LibraryCall", "LowLevelCall", "Send", "Transfer", "InternalCall", "SolidityCall", "EventCall", "Assignment", "Binary", "Unary", "Condition", "Return", "Index", "Member", "TypeConversion", "NewContract", "Length"]
ARI = ["+", "-", "*", "/", "%", "**"]
DET = ["reentrancy-eth", "reentrancy-no-eth", "reentrancy-benign", "reentrancy-events", "reentrancy-unlimited-gas", "controlled-delegatecall", "delegatecall-loop", "timestamp"]
def feats(n, NT):
    from slither.core.cfg.node import NodeType
    x = np.zeros(NT + len(OPS) + len(ARI) + 8, np.uint8); x[list(NodeType).index(n.type)] = 1; b = NT
    for ir in n.irs:
        k = type(ir).__name__
        if k in OPS: x[b + OPS.index(k)] = 1
        if k == "Binary" and getattr(ir.type, "value", None) in ARI: x[b + len(OPS) + ARI.index(ir.type.value)] = 1
    b += len(OPS) + len(ARI); e = str(n.expression or ""); rd = {str(v) for v in n.solidity_variables_read}
    x[b:] = [bool(n.state_variables_read), bool(n.state_variables_written), bool(rd & {"now", "block.timestamp"}), any(r.startswith("block.") for r in rd),
             "delegatecall" in e or "callcode" in e, ".call" in e, "msg.sender" in rd, "msg.value" in rd]
    return x
def one(a):
    i, code = a; t = time.time(); err = "no compiler"
    from slither import Slither
    from slither.core.cfg.node import NodeType
    from slither.detectors import all_detectors as D
    NT = len(list(NodeType)); f = tempfile.NamedTemporaryFile("w", suffix=".sol", delete=False, encoding="utf-8"); f.write(code); f.close()
    try:
        for v in candidates(code):
            try: s = Slither(f.name, solc="solc/%d.%d.%d/solc.exe" % v, disable_solc_warnings=True)
            except BaseException as q: err = type(q).__name__ + str(q)[-150:]; continue
            idx, X, E = {}, [], []
            for c in s.contracts:
                for fn in list(c.functions_declared) + list(c.modifiers_declared):
                    for n in fn.nodes: idx[id(n)] = len(X); X.append(feats(n, NT))
            for c in s.contracts:
                for fn in list(c.functions_declared) + list(c.modifiers_declared):
                    for n in fn.nodes: E += [(idx[id(n)], idx[id(m)]) for m in n.sons if id(m) in idx]
            ts = time.time() - t; hits = []
            if DODET:
                for k in vars(D).values():
                    if getattr(k, "ARGUMENT", None) in DET: s.register_detector(k)
                r = s.run_detectors(); hits = sorted({h["check"] for g in r for h in g})
            return i, dict(X=np.array(X, np.uint8), E=np.array(E, np.int32).reshape(-1, 2), hits=hits, solc=v, t_cfg=ts, t_all=time.time() - t)
    except BaseException as q: err = "post " + type(q).__name__ + str(q)[-150:]
    finally: os.unlink(f.name)
    return i, dict(err=err, t_all=time.time() - t)
DODET = sys.argv[1] == "labeled"
if __name__ == "__main__":
    which, N, budget = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]); out = f"data/cfg_{which}.pkl"
    done = pickle.load(open(out, "rb")) if os.path.exists(out) else {}
    if which == "labeled": code, _ = load_labeled(); jobs = [(i, c) for i, c in enumerate(code)][:N]
    else:
        nm = sorted(x for x in zipfile.ZipFile("data/smartbugs-wild.zip").namelist() if x.endswith(".sol")); nm = [n for k in range(24) for n in nm[k::24]]
        ok = np.where(np.load("data/overlap.npz")["best"] < .8)[0]; z = zipfile.ZipFile("data/smartbugs-wild.zip")
        jobs = [(int(i), z.read(nm[i]).decode("utf-8", "ignore")) for i in np.random.default_rng(0).permutation(ok)[:N]]
    jobs = [j for j in jobs if j[0] not in done]; t = time.time()
    p = Pool(7, maxtasksperchild=60); it = p.imap_unordered(one, jobs)
    try:
        while time.time() - t < budget: i, r = it.next(timeout=max(1, budget - (time.time() - t))); done[i] = r
    except StopIteration: print("complete")
    except Exception as e: print("budget reached", type(e).__name__)
    p.terminate(); pickle.dump(done, open(out + ".tmp", "wb")); os.replace(out + ".tmp", out)
    ok = [r for r in done.values() if "err" not in r]; print(which, "done", len(done), "ok", len(ok), "sec", round(time.time() - t))
    from collections import Counter; print(Counter(r["err"][:110] for r in done.values() if "err" in r).most_common(4))
    if ok: print("nodes med", np.median([len(r["X"]) for r in ok]), "t_cfg med", np.median([r["t_cfg"] for r in ok]), "t_all med", np.median([r["t_all"] for r in ok]), "hits", Counter(h for r in ok for h in r["hits"]))
