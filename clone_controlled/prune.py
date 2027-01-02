"""Reachability pruning: removes private/internal functions and modifiers that no entry point can reach by name.
Entry points are everything outside such definitions (public, external, and default-visibility functions, constructors, state initialisers) -> breadth-first search over identifiers.
Name-based and therefore conservative: an overloaded or overridden name is kept as soon as one use exists. usage: prune.py WORKERS -> data/prune.pkl (source and CFG of pruned contracts)"""
import sys, re, os, pickle, json, time
_T = re.compile(r"\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])*'|[A-Za-z_$][\w$]*|\S|\s+")
_S = re.compile(r"(\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])*')|/\*.*?\*/|//[^\n]*", re.S)
def strip(code): return _S.sub(lambda m: m.group(1) or " ", code)   # comment markers inside strings (URLs) are kept
def prune(code):
    """returns (source without comments and without unreachable definitions, number removed)"""
    t = _T.findall(strip(code)); n = len(t); seg = []; i = 0; wd = lambda s: s[0].isalpha() or s[0] in "_$"
    while i < n:
        if t[i] in ("function", "modifier"):
            j = i + 1
            while j < n and t[j].isspace(): j += 1
            if j < n and wd(t[j]):
                k = j + 1; d = 0; h = set()
                while k < n and not (d == 0 and t[k] in "{;"):
                    d += (t[k] == "(") - (t[k] == ")"); h.add(t[k]) if d == 0 else None; k += 1
                if k < n and t[k] == "{":
                    e = k; d = 0
                    while e < n:
                        d += (t[e] == "{") - (t[e] == "}"); e += 1
                        if d == 0: break
                    if d == 0 and (t[i] == "modifier" or h & {"private", "internal"}): seg.append((i, e, t[j])); i = e; continue
        i += 1
    if not seg: return "".join(t), 0
    inseg = [-1] * n
    for q, (a, b, _) in enumerate(seg): inseg[a:b] = [q] * (b - a)
    use = {w for w, q in zip(t, inseg) if q < 0 and wd(w)}; body = [{w for w in t[a:b] if wd(w)} for a, b, _ in seg]; live = set(); ch = True
    # inside a kept definition every identifier counts as a use, so the search never drops code that a reachable function names
    while ch:
        ch = False
        for q, (_, _, nm) in enumerate(seg):
            if q not in live and nm in use: live.add(q); use |= body[q]; ch = True
    return "".join(w for w, q in zip(t, inseg) if q < 0 or q in live), len(seg) - len(live)
LIVE = "function zz9() public returns (uint) { return block.timestamp; }"
def addlive(code): c = strip(code); k = c.rfind("}"); return c[:k] + " " + LIVE + " }" if k > 0 else c
def job(a):
    import cfg2
    k, code = a; return k, cfg2.one2((k, code))[1]
if __name__ == "__main__":
    from common import *; from multiprocessing import Pool; import numpy as np
    lab, _ = load_labeled(); R = pickle.load(open("data/robust.pkl", "rb")); ids = [str(k) for k in np.load("data/cgt/meta.npz")["ids"]]; J = {}; src = {}; cnt = {}
    for i, c in enumerate(lab): src["L", i], cnt["L", i] = prune(c)
    for k in ids: src["C", k], cnt["C", k] = prune(open(f"data/cgt/source/{k}.sol", encoding="utf-8", errors="ignore").read())
    for i in R["pick"]:
        src["live", i] = addlive(lab[i]); src["plive", i], _ = prune(src["live", i]); src["prename", i], _ = prune(R["code"][i, "rename"])
        for d in ("deadcall", "deadtime", "deaddelegate"): assert "zz9" not in prune(R["code"][i, d])[0]   # the inserted function is always removed
    todo = [(k, s) for k, s in src.items() if not (k[0] in "LC" and cnt[k] == 0)]; print("labeled pruned", sum(v > 0 for k, v in cnt.items() if k[0] == "L"), "cgt pruned", sum(v > 0 for k, v in cnt.items() if k[0] == "C"), "definitions", sum(cnt.values()), "jobs", len(todo), flush=True)
    done = pickle.load(open("data/prune_part.pkl", "rb")) if os.path.exists("data/prune_part.pkl") else {}; old = pickle.load(open("data/prune.pkl", "rb"))["src"] if done and os.path.exists("data/prune.pkl") else {}; todo = [j for j in todo if j[0] not in done or old.get(j[0]) != j[1]]; print("to build", len(todo), flush=True); t = time.time()
    with Pool(int(sys.argv[1]), maxtasksperchild=40) as p:
        for n, (k, r) in enumerate(p.imap_unordered(job, todo)):
            done[k] = r
            if n % 300 == 299: print(n + 1, round(time.time() - t), "s", flush=True); pickle.dump(done, open("data/prune_part.pkl", "wb"))
    pickle.dump(dict(src=src, cnt=cnt, cfg=done), open("data/prune.pkl", "wb")); print("done", len(done), "failed", sum("err" in r for r in done.values()), {a: sum("err" in r for k, r in done.items() if k[0] == a) for a in ("L", "C", "live", "plive", "prename")})
