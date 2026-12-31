"""Evasion by behavior-preserving or dead-code edits, GNN/CNN/hybrid/keyword. usage: robust.py prep WORKERS | robust.py eval SEED
rename: user identifiers replaced; strip: comments removed and whitespace normalized; deadcall: an uncalled private function containing msg.sender.call is appended to each contract with no such call (label should not change to RE)
deadtime / deaddelegate: same with block.timestamp and delegatecall. Clone-disjoint models are retrained per fold and scored on the edited test contracts."""
import sys, pickle, re, json, os
from multiprocessing import Pool
W = sys.argv[1:]
from common import *; from common import _C1, _C2, _LEX
DEAD = {"deadcall": "function zz9(address a) private { a.call(\"\"); }", "deadtime": "function zz9() private { uint t = block.timestamp; if (t > 0) { t = 0; } }", "deaddelegate": "function zz9(address a) private { a.delegatecall(\"\"); }"}
RES = KW | set("""i j k anonymous indexed pragma experimental abicoder as catch try override virtual immutable unchecked fallback receive wei szabo finney ether seconds minutes hours days weeks years throw var hex unicode keccak256 sha3 sha256 ripemd160 ecrecover addmod mulmod blockhash log0 log1 log2 log3 log4 data sig length push pop selector encode encodePacked encodeWithSelector encodeWithSignature decode abi coinbase difficulty gaslimit gasleft gasprice byte fixed ufixed super switch case let default leave result""".split())
def edit(code, kind):
    c = _C2.sub(" ", _C1.sub(" ", code))
    if kind == "strip": return c
    if kind == "rename":                                    # only names declared in the file as contract, function, modifier, event, struct, or enum are renamed
        nm = set(re.findall(r"\b(?:contract|library|interface|function|modifier|event|struct|enum)\s+([A-Za-z_$][\w$]*)", c)) - RES - set(re.findall(r"\.\s*([A-Za-z_$][\w$]*)", c)); q = {n: f"v{i}x" for i, n in enumerate(sorted(nm))}
        return re.sub(r"\"[^\"\n]*\"|'[^'\n]*'|[A-Za-z_$][\w$]*", lambda m: q.get(m.group(0), m.group(0)), c)
    k = c.rfind("}"); return c[:k] + " " + DEAD[kind] + " }" if k > 0 else c
KIND = ["rename", "deadcall", "deadtime", "deaddelegate"]
def job(a):
    import cfg2
    (i, kind), code = a; return (i, kind), cfg2.one2(((i, kind), code))[1]
if __name__ == "__main__" and W[0] == "prep":
    import numpy as np
    code, y = load_labeled(); C = pickle.load(open("data/cfg2_labeled.pkl", "rb")); g = np.load("data/meta.npz")["g8"]; rng = np.random.default_rng(0); y = np.array(y); pick = []
    for k in range(4):                                      # one contract per clone cluster, at most 100 per class, original compiles
        seen = set(); n = 0
        for i in rng.permutation(np.where(y == k)[0]):
            if g[i] in seen or "err" in C[i]: continue
            seen.add(g[i]); pick.append(int(i)); n += 1
            if n == 100: break
    jobs = [((i, k), edit(code[i], k)) for i in pick for k in KIND]
    with Pool(int(W[1]), maxtasksperchild=40) as p: R = dict(p.imap_unordered(job, jobs))
    pickle.dump(dict(pick=pick, R=R, code={k: v for k, v in jobs}), open("data/robust.pkl", "wb")); import collections; print(len(pick), collections.Counter(k[1] + (":ok" if "err" not in r else ":fail") for k, r in R.items()))
