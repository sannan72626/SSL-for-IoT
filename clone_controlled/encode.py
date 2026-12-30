"""Compact integer encoding -> data/enc_{ws,lex}.npz (global ids; 0=pad). Per-fold vocabularies are lookup tables over these ids."""
import pickle, numpy as np, gc
from common import *
lab, un = pickle.load(open("data/labeled.pkl", "rb")), pickle.load(open("data/unlabeled.pkl", "rb"))
for name, key, uk, ck in (("ws", "W", 0, "cw"), ("lex", "L", 1, "cl")):
    g = {}; 
    def enc(seqs):
        a = np.zeros((len(seqs), MAXLEN), np.int32)
        for i, s in enumerate(seqs): q = [g.setdefault(t, len(g) + 1) for t in s[:MAXLEN]]; a[i, :len(q)] = q
        return a
    full = [np.array([g.setdefault(t, len(g) + 1) for t in s], np.int32) for s in lab[key]]
    L = enc(lab[key]); U = enc([u[uk] for u in un["U"]]); uc = np.zeros(len(g) + 1, np.int64)
    for t, c in un[ck]:
        if t in g: uc[g[t]] = c
    np.savez(f"data/enc_{name}.npz", L=L, U=U, uc=uc, full=np.concatenate(full), off=np.cumsum([0] + [len(f) for f in full])); print(name, len(g), U.shape)
np.savez("data/meta.npz", y=lab["y"], **{f"g{int(k*10)}": v for k, v in lab["groups"].items()})
