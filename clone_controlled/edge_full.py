"""End-to-end gateway test of the proposed detector (pruning, 4,096 tokens, CFG) on a Linux/ARM board. usage: edge_full.py NAME WORKERS  (run in ~/edgebench)
source -> solc (x86-64 binary under qemu-user) + Slither CFG -> CFG-GNN (CPU, 1 thread) -> sign -> Besu commit through 127.0.0.1:8550 (SSH tunnel to the validator host)"""
import sys, os, time, json, hashlib, warnings, threading, subprocess, re, resource; warnings.filterwarnings("ignore")
import multiprocessing as mp, numpy as np
RPC = "http://127.0.0.1:8550"
def worker(core, q, out, addr, ready, go):
    os.sched_setaffinity(0, {core}); sys.argv = ["x", "gateway", "0", "0"]
    import torch, torch.nn as nn, torch.nn.functional as F, cfg; torch.set_num_threads(1)
    from torch_geometric.nn import GraphConv, global_mean_pool, global_max_pool; from slither import Slither; from prune import prune; from common import lex
    from web3 import Web3; from web3.middleware import geth_poa_middleware as poa; from eth_account import Account; from eth_account.messages import encode_defunct
    S = torch.load("full.pt"); i_, f_, o_ = nn.Linear(S["dim"], 64), nn.Linear(512, 256), nn.Linear(256, 4); e_ = nn.Embedding(S["sd"]["e.weight"].shape[0], 128, padding_idx=0); cs_ = nn.ModuleList(nn.Conv1d(128, 128, k) for k in (3, 4, 5)); V_, W_ = S["vocab"], S["W"]; gs = nn.ModuleList(GraphConv(64, 64) for _ in range(3)); nn.ModuleDict(dict(i=i_, g=gs, f=f_, o=o_, e=e_, c=cs_)).load_state_dict(S["sd"]); hm = hashlib.sha256(open("full.pt", "rb").read()).digest()
    def infer(src, X, E):
        with torch.no_grad():
            v = F.relu(i_(torch.tensor(X).float())); e = torch.tensor(E).long().t(); b = torch.zeros(len(X), dtype=torch.long)
            for c in gs: v = v + F.relu(c(v, e))
            t = [V_.get(x, 1) for x in lex(src)[:W_]]; x = torch.zeros(1, W_, dtype=torch.long); x[0, :len(t)] = torch.tensor(t, dtype=torch.long); z = e_(x).transpose(1, 2)   # same zero padding as in training
            return o_(F.relu(f_(torch.cat([F.relu(c(z)).amax(2) for c in cs_] + [global_mean_pool(v, b), global_max_pool(v, b)], 1)))).softmax(1)[0].numpy()
    w = Web3(Web3.HTTPProvider(RPC)); w.middleware_onion.inject(poa, layer=0); acc = Account.create(); n = 0
    c = w.eth.contract(addr, abi=json.load(open("AuditLog.json"))["contracts"]["AuditLog.sol:AuditLog"]["abi"]); ready.release(); go.wait()
    while (job := q.get()) is not None:
        i, code = job; t0 = time.perf_counter(); ps, _ = prune(code); _, r = cfg.one((i, ps)); t1 = time.perf_counter(); ok = "err" not in r and len(r["X"]); p = infer(ps, r["X"], r["E"].reshape(-1, 2)) if ok else np.zeros(4); t2 = time.perf_counter()
        d = int(p.argmax()) if ok and p.max() >= .9 else 255; ev = hashlib.sha256(code.encode() + str(r.get("solc", r.get("err"))).encode()).digest()
        b = hashlib.sha256(code.encode()).digest() + (p * 65535).astype(">u2").tobytes() + bytes([d]) + hm + (1).to_bytes(4, "big") + ev + int(time.time()).to_bytes(8, "big"); b += Account.sign_message(encode_defunct(b), acc.key).signature; assert len(b) == 182
        h = w.eth.send_raw_transaction(Account.sign_transaction(c.functions.append(b).build_transaction(dict(chainId=1337, gasPrice=0, gas=250000, nonce=n, **{"from": acc.address})), acc.key).rawTransaction); n += 1; t3 = time.perf_counter()
        while True:
            try: w.eth.get_transaction_receipt(h); break
            except Exception: time.sleep(.02)
        t4 = time.perf_counter(); out.put((bool(ok), d == 255, t1 - t0, t2 - t1, t3 - t2, t4 - t3, t4 - t0, os.getpid(), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, i, p.tolist()))
class Monitor(threading.Thread):                          # board power (Jetson only) and temperature, 1 Hz
    def __init__(s): super().__init__(daemon=True); s.P, s.T, s.C, s.M, s.go = [], [], [], [], True
    def run(s):
        try: tp = subprocess.Popen(["tegrastats", "--interval", "1000"], stdout=subprocess.PIPE, text=True)
        except FileNotFoundError: tp = None
        while s.go:
            if tp: m = re.search(r"VDD_IN (\d+)mW", tp.stdout.readline()); m and s.P.append(int(m.group(1)) / 1e3)
            else: time.sleep(1)
            import psutil; s.C.append(psutil.cpu_percent()); s.M.append(psutil.virtual_memory().used / 2**20)
            s.T.append(max(int(open(f"/sys/class/thermal/{z}/temp").read() or 0) / 1e3 for z in os.listdir("/sys/class/thermal") if z.startswith("thermal_zone") and _ok(z)))
        tp and tp.kill()
def _ok(z):
    try: int(open(f"/sys/class/thermal/{z}/temp").read()); return True
    except Exception: return False
if __name__ == "__main__":
    mp.set_start_method("spawn")   # fork would share one HTTP connection between workers
    from web3 import Web3; from web3.middleware import geth_poa_middleware as poa; from eth_account import Account
    name, k = sys.argv[1], int(sys.argv[2]); jobs = json.load(open("jobs.json"))[:40 * k]
    w = Web3(Web3.HTTPProvider(RPC)); w.middleware_onion.inject(poa, layer=0); rtt = [(lambda t: (w.eth.block_number, time.perf_counter() - t)[1])(time.perf_counter()) for _ in range(20)]; a = Account.create(); art = json.load(open("AuditLog.json"))["contracts"]["AuditLog.sol:AuditLog"]
    h = w.eth.send_raw_transaction(Account.sign_transaction(w.eth.contract(abi=art["abi"], bytecode=art["bin"]).constructor().build_transaction(dict(chainId=1337, gasPrice=0, gas=1500000, nonce=0, **{"from": a.address})), a.key).rawTransaction); addr = w.eth.wait_for_transaction_receipt(h, poll_latency=.05).contractAddress
    M0 = Monitor(); M0.start(); time.sleep(15); M0.go = False; M0.join()
    q, out, ready, go = mp.Queue(), mp.Queue(), mp.Semaphore(0), mp.Event(); P = [mp.Process(target=worker, args=(j, q, out, addr, ready, go)) for j in range(k)]; [p.start() for p in P]; [ready.acquire() for _ in P]
    [q.put(tuple(j)) for j in jobs]; [q.put(None) for _ in P]; M = Monitor(); M.start(); t = time.perf_counter(); go.set(); R = [out.get(timeout=300) for _ in jobs]; T = time.perf_counter() - t; M.go = False; [p.join() for p in P]; M.join()
    A = np.array([r[2:7] for r in R]); mem = {}; [mem.__setitem__(r[7], max(mem.get(r[7], 0), r[8])) for r in R]
    res = dict(board=name, workers=k, n=len(R), cfg_ok=sum(r[0] for r in R), review=sum(r[1] for r in R), throughput_per_min=60 * len(R) / T, peak_worker_MB=max(mem.values()), rtt_ms=1e3 * float(np.median(rtt)), temp_max=max(M.T), temp_idle=float(np.median(M0.T)), cpu_percent=float(np.mean(M.C[1:])), sys_mem_peak_MB=max(M.M), sys_mem_idle_MB=float(np.median(M0.M)), model_kB=os.path.getsize('full.pt') / 1e3,
        **{f"{s}_{m}": float(np.percentile(A[:, j], v)) for j, s in enumerate(("cfg", "infer", "sign", "commit", "total")) for m, v in (("median", 50), ("p95", 95))})
    if M.P: res.update(power_idle_W=float(np.mean(M0.P)), power_W=float(np.mean(M.P)), J_per_contract=float(np.mean(M.P)) * T / len(R), J_above_idle=(float(np.mean(M.P)) - float(np.mean(M0.P))) * T / len(R))
    print(json.dumps(res)); json.dump(dict(res, probs={r[9]: r[10] for r in R}), open(f"full_{name}_{k}.json", "w"))
