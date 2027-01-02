"""Effect of pruning on compilation and graph size -> results/prune_stats.json"""
import pickle, json, numpy as np
P = pickle.load(open('data/prune.pkl', 'rb')); o = {}; e = lambda r: r is None or 'err' in r
for a, f in (('L', 'labeled'), ('C', 'cgt')):
    C = pickle.load(open(f'data/cfg2_{f}.pkl', 'rb')); ks = [k for k in P['cfg'] if k[0] == a]; br = [k for k in ks if e(P['cfg'][k]) and not e(C.get(k[1]))]; fx = [k for k in ks if not e(P['cfg'][k]) and e(C.get(k[1]))]
    n = [1 - len(P['cfg'][k]['X']) / len(C[k[1]]['X']) for k in ks if not e(P['cfg'][k]) and not e(C.get(k[1]))]
    o[f] = dict(total=sum(k[0] == a for k in P['cnt']), pruned=len(ks), broken=len(br), fixed=len(fx), node_reduction_median=float(np.median(n)), definitions=sum(v for k, v in P['cnt'].items() if k[0] == a)); print(f, o[f], [P['cfg'][k]['err'][-130:] for k in br[:3]])
json.dump(o, open('results/prune_stats.json', 'w'), indent=1)
