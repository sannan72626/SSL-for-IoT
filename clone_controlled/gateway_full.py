"""End-to-end gateway test on a CPU-limited host: source -> solc+Slither CFG -> CFG-GNN -> sign -> Besu commit. gateway_full.py N REPEAT   (proposed detector)
Each worker is pinned to one logical CPU; Besu validators are pinned to the last four."""
import sys, os, time, json, hashlib, warnings; warnings.filterwarnings("ignore")
import multiprocessing as mp, numpy as np, psutil
def worker(core, q, out, addr, ready, go):
    me = psutil.Process(); me.cpu_affinity([core]); sys.argv = ["x", "gateway", "0", "0"]
    import torch, torch.nn as nn, torch.nn.functional as F, cfg; torch.set_num_threads(1)
    from torch_geometric.nn import GraphConv, global_mean_pool, global_max_pool; from slither import Slither; from prune import prune; from common import lex
    from web3 import Web3; from web3.middleware import geth_poa_middleware as poa; from eth_account import Account; from eth_account.messages import encode_defunct
    S = torch.load("results/full.pt"); i_, f_, o_ = nn.Linear(S["dim"], 64), nn.Linear(512, 256), nn.Linear(256, 4); e_ = nn.Embedding(S["sd"]["e.weight"].shape[0], 128, padding_idx=0); cs_ = nn.ModuleList(nn.Conv1d(128, 128, k) for k in (3, 4, 5)); V_, W_ = S["vocab"], S["W"]; gs = nn.ModuleList(GraphConv(64, 64) for _ in range(3)); net = nn.ModuleDict(dict(i=i_, g=gs, f=f_, o=o_, e=e_, c=cs_)); net.load_state_dict(S["sd"]); hm = hashlib.sha256(open("results/full.pt", "rb").read()).digest()
    def infer(src, X, E):
        with torch.no_grad():
            v = F.relu(i_(torch.tensor(X).float())); e = torch.tensor(E).long().t(); b = torch.zeros(len(X), dtype=torch.long)
            for c in gs: v = v + F.relu(c(v, e))
            t = [V_.get(x, 1) for x in lex(src)[:W_]]; x = torch.zeros(1, W_, dtype=torch.long); x[0, :len(t)] = torch.tensor(t, dtype=torch.long); z = e_(x).transpose(1, 2)   # same zero padding as in training
            return o_(F.relu(f_(torch.cat([F.relu(c(z)).amax(2) for c in cs_] + [global_mean_pool(v, b), global_max_pool(v, b)], 1)))).softmax(1)[0].numpy()
    w = Web3(Web3.HTTPProvider("http://127.0.0.1:8550")); w.middleware_onion.inject(poa, layer=0); acc = Account.create(); n = 0
    c = w.eth.contract(addr, abi=json.load(open("ledger/AuditLog.json"))["contracts"]["AuditLog.sol:AuditLog"]["abi"]); peak = 0; ready.release(); go.wait()
    while (job := q.get()) is not None:
        i, code = job; t0 = time.perf_counter(); ps, _ = prune(code); _, r = cfg.one((i, ps)); t1 = time.perf_counter(); ok = "err" not in r and len(r["X"]); p = infer(ps, r["X"], r["E"].reshape(-1, 2)) if ok else np.zeros(4); t2 = time.perf_counter()
        d = int(p.argmax()) if ok and p.max() >= .9 else 255; ev = hashlib.sha256(code.encode() + str(r.get("solc", r.get("err"))).encode()).digest()
        b = hashlib.sha256(code.encode()).digest() + (p * 65535).astype(">u2").tobytes() + bytes([d]) + hm + (1).to_bytes(4, "big") + ev + int(time.time()).to_bytes(8, "big"); b += Account.sign_message(encode_defunct(b), acc.key).signature; assert len(b) == 182
        h = w.eth.send_raw_transaction(Account.sign_transaction(c.functions.append(b).build_transaction(dict(chainId=1337, gasPrice=0, gas=250000, nonce=n, **{"from": acc.address})), acc.key).rawTransaction); n += 1; t3 = time.perf_counter()
        while True:
            try: w.eth.get_transaction_receipt(h); break
            except Exception: time.sleep(.02)
        t4 = time.perf_counter(); peak = max(peak, me.memory_info().peak_wset); out.put((bool(ok), d == 255, t1 - t0, t2 - t1, t3 - t2, t4 - t3, t4 - t0, os.getpid(), peak, i, p.tolist()))
if __name__ == "__main__":
    from common import load_labeled; from web3 import Web3; from web3.middleware import geth_poa_middleware as poa; from eth_account import Account
    for p in json.load(open("ledger/netdata/pids.json")): psutil.Process(p).cpu_affinity([8, 9, 10, 11])
    w = Web3(Web3.HTTPProvider("http://127.0.0.1:8550")); w.middleware_onion.inject(poa, layer=0); a = Account.create(); art = json.load(open("ledger/AuditLog.json"))["contracts"]["AuditLog.sol:AuditLog"]
    h = w.eth.send_raw_transaction(Account.sign_transaction(w.eth.contract(abi=art["abi"], bytecode=art["bin"]).constructor().build_transaction(dict(chainId=1337, gasPrice=0, gas=1500000, nonce=0, **{"from": a.address})), a.key).rawTransaction); addr = w.eth.wait_for_transaction_receipt(h, poll_latency=.05).contractAddress
    code, _ = load_labeled(); pick = np.random.default_rng(1).choice(len(code), int(sys.argv[1]), replace=False); res = []
    for k in (1, 2, 4):
        q, out, ready, go = mp.Queue(), mp.Queue(), mp.Semaphore(0), mp.Event(); jobs = pick[:len(pick) * k // 4]
        P = [mp.Process(target=worker, args=(2 * j if j < 4 else j, q, out, addr, ready, go)) for j in range(k)]; [p.start() for p in P]; [ready.acquire() for _ in P]
        [q.put((int(i), code[i])) for i in jobs]; [q.put(None) for _ in P]; t = time.perf_counter(); go.set(); R = [out.get(timeout=200) for _ in jobs]; T = time.perf_counter() - t; [p.join() for p in P]
        A = np.array([r[2:7] for r in R]); mem = {}; [mem.__setitem__(r[7], max(mem.get(r[7], 0), r[8])) for r in R]
        res.append(dict(workers=k, n=len(R), cfg_ok=sum(r[0] for r in R), review=sum(r[1] for r in R), throughput_per_min=60 * len(R) / T, peak_worker_MB=max(mem.values()) / 2**20, **{f"{s}_{m}": float(np.percentile(A[:, j], v)) for j, s in enumerate(("cfg", "infer", "sign", "commit", "total")) for m, v in (("median", 50), ("p95", 95))})); print(res[-1], flush=True)
    json.dump(res, open(f"results/gwfull_{sys.argv[2]}.json", "w"), indent=1); json.dump({r[9]: r[10] for r in R}, open(f"results/gwfull_probs_{sys.argv[2]}.json", "w"))
