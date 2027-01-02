"""Running example of the paper (Fig. 2): exported detector on the example with and without pruning -> results/example.json"""
import re, sys, json, hashlib, warnings; warnings.filterwarnings("ignore"); sys.argv = ["x", "gateway", "0", "0"]
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, cfg; from torch_geometric.nn import GraphConv, global_mean_pool, global_max_pool; from prune import prune; from common import lex, CLASSES
if __name__ == "__main__":
    t = open("../body.tex", encoding="utf-8").read(); src = "pragma solidity ^0.4.24;\n" + re.search(r"\\begin\{lstlisting\}\n(.*?)\\end\{lstlisting\}", t, re.S).group(1)
    S = torch.load("results/full.pt"); i_, f_, o_ = nn.Linear(S["dim"], 64), nn.Linear(512, 256), nn.Linear(256, 4); e_ = nn.Embedding(S["sd"]["e.weight"].shape[0], 128, padding_idx=0); cs = nn.ModuleList(nn.Conv1d(128, 128, k) for k in (3, 4, 5)); gs = nn.ModuleList(GraphConv(64, 64) for _ in range(3)); nn.ModuleDict(dict(i=i_, g=gs, f=f_, o=o_, e=e_, c=cs)).load_state_dict(S["sd"]); out = {}
    for name, s in (("original", src), ("pruned", prune(src)[0])):
        _, r = cfg.one((0, s)); assert "err" not in r, r; v = F.relu(i_(torch.tensor(r["X"]).float())); e = torch.tensor(r["E"].reshape(-1, 2)).long().t(); b = torch.zeros(len(v), dtype=torch.long)
        for g in gs: v = v + F.relu(g(v, e))
        q = [S["vocab"].get(x, 1) for x in lex(s)[:S["W"]]]; x = torch.zeros(1, S["W"], dtype=torch.long); x[0, :len(q)] = torch.tensor(q); z = e_(x).transpose(1, 2)
        p = o_(F.relu(f_(torch.cat([F.relu(c(z)).amax(2) for c in cs] + [global_mean_pool(v, b), global_max_pool(v, b)], 1)))).softmax(1)[0].detach().numpy(); out[name] = dict(tokens=len(q), nodes=len(v), p=dict(zip(CLASSES, p.round(4).tolist())))
    print(prune(src)[0]); print(json.dumps(out, indent=1)); json.dump(out, open("results/example.json", "w"), indent=1)
