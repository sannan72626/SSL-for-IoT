"""CFG plus dependency edges. usage: cfg2.py labeled|cgt WORKERS BUDGET_S  -> data/cfg2_<set>.pkl (resumable)
E: control flow, L: local def-use, S: state-variable write->read (storage dependency), C: call node -> entry of callee declared in the file (internal, library, or cross-contract)"""
import sys, os, re, pickle, time, tempfile, logging, collections
from multiprocessing import Pool
W = sys.argv[1:]; sys.argv = ["cfg.py", "labeled", "0", "0"]
import cfg; from cfg import *; logging.disable(logging.CRITICAL)
CAP = 40
def one2(a):
    i, code = a; t = time.time(); err = "no compiler"
    from slither import Slither
    from slither.core.cfg.node import NodeType
    from slither.detectors import all_detectors as D
    NT = len(list(NodeType)); f = tempfile.NamedTemporaryFile("w", suffix=".sol", delete=False, encoding="utf-8"); f.write(code); f.close()
    try:
        for v in candidates(code):
            try: s = Slither(f.name, solc="solc/%d.%d.%d/solc.exe" % v, disable_solc_warnings=True)
            except BaseException as q: err = type(q).__name__ + str(q)[-150:]; continue
            idx, X, Q = {}, [], dict(E=set(), L=set(), S=set(), C=set()); fns = [(c, fn) for c in s.contracts for fn in list(c.functions_declared) + list(c.modifiers_declared)]
            for c, fn in fns:
                for n in fn.nodes: idx[id(n)] = len(X); X.append(feats(n, NT))
            entry = {id(fn): idx[id(fn.nodes[0])] for c, fn in fns if fn.nodes}; sw, sr = collections.defaultdict(list), collections.defaultdict(list)
            for c, fn in fns:
                lw, lr = collections.defaultdict(list), collections.defaultdict(list)
                for n in fn.nodes:
                    k = idx[id(n)]; Q["E"] |= {(k, idx[id(m)]) for m in n.sons if id(m) in idx}
                    for x in n.local_variables_written: lw[id(x)].append(k)
                    for x in n.local_variables_read: lr[id(x)].append(k)
                    for x in n.state_variables_written: sw[id(x)].append(k)
                    for x in n.state_variables_read: sr[id(x)].append(k)
                    cs = list(n.internal_calls) + [q[1] for q in n.high_level_calls] + [q[1] for q in n.library_calls]
                    Q["C"] |= {(k, entry[id(q)]) for q in cs if id(q) in entry}
                for w, r, key in ((lw, lr, "L"),):
                    for x in w: Q[key] |= {(p, q) for p in w[x][:CAP] for q in r.get(x, [])[:CAP] if p != q}
            for x in sw: Q["S"] |= {(p, q) for p in sw[x][:CAP] for q in sr.get(x, [])[:CAP] if p != q}
            for k in vars(D).values():
                if getattr(k, "ARGUMENT", None) in DET + ["unchecked-lowlevel", "unchecked-send"]: s.register_detector(k)
            r = s.run_detectors(); hits = sorted({h["check"] for g in r for h in g})
            return i, dict(X=np.array(X, np.uint8), hits=hits, solc=v, t=time.time() - t, **{k: np.array(sorted(e), np.int32).reshape(-1, 2) for k, e in Q.items()})
    except BaseException as q: err = "post " + type(q).__name__ + str(q)[-150:]
    finally: os.unlink(f.name)
    return i, dict(err=err)
if __name__ == "__main__":
    which, nw, budget = W[0], int(W[1]), float(W[2]); out = f"data/cfg2_{which}.pkl"; done = pickle.load(open(out, "rb")) if os.path.exists(out) else {}
    if which == "labeled": jobs = list(enumerate(load_labeled()[0]))
    else: jobs = [(n[:-4], open("data/cgt/source/" + n, encoding="utf-8", errors="ignore").read()) for n in sorted(os.listdir("data/cgt/source"))]
    jobs = [j for j in jobs if j[0] not in done]; t = time.time(); p = Pool(nw, maxtasksperchild=40); it = p.imap_unordered(one2, jobs)
    try:
        while time.time() - t < budget: i, r = it.next(timeout=max(1, budget - (time.time() - t))); done[i] = r
    except StopIteration: print("complete")
    except Exception as e: print("budget reached", type(e).__name__)
    p.terminate(); pickle.dump(done, open(out + ".tmp", "wb")); os.replace(out + ".tmp", out); ok = [r for r in done.values() if "err" not in r]
    print(which, "done", len(done), "ok", len(ok), "sec", round(time.time() - t), {k: float(np.median([len(r[k]) for r in ok])) for k in "XELSC"}, collections.Counter(r["err"][:70] for r in done.values() if "err" in r).most_common(4))
