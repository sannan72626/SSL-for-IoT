"""Trains the CFG-GNN once (cluster-disjoint validation) and saves results/gnn.pt for the gateway test."""
import sys; sys.argv = ["train.py", "disjoint", "0", "gnn:sup"]; src = open("train.py").read(); exec(src[:src.index('os.makedirs("results/oof"')])
a, b = next(StratifiedGroupKFold(8, shuffle=True, random_state=0).split(np.arange(len(y)), y, g)); m = fit("gnn", "sup", None, GL, torch.tensor(a, device=D), torch.tensor(b, device=D), None, None, 0)
torch.save(dict(dim=DIM, sd={k: v.cpu() for k, v in m.state_dict().items()}), "results/gnn.pt"); print("saved", DIM)
