"""dist_bench.py N | fault N | merkle   (on a board, in ~/edgebench; validator 0 answers on 127.0.0.1:8650)"""
import sys, os, json, time, threading, hashlib, warnings; warnings.filterwarnings("ignore")
import numpy as np, requests
from eth_account import Account; from eth_account.messages import encode_defunct
q = lambda v: dict(n=len(v), median=float(np.median(v)), p95=float(np.percentile(v, 95)), max=float(max(v)))
acc = Account.create()
def record(sign=True):
    b = os.urandom(32) + os.urandom(8) + b"\x01" + os.urandom(32) + (1).to_bytes(4, "big") + os.urandom(32) + int(time.time()).to_bytes(8, "big"); return b + (Account.sign_message(encode_defunct(b), acc.key).signature if sign else os.urandom(65))
if sys.argv[1] == "merkle":                       # append-only signed Merkle log (RFC 6962 hashing), one fsync and one signed tree head per record
    H = lambda x: hashlib.sha256(x).digest(); size = 0; front = []; L = [[]]; f = open("merkle.log", "wb"); T = []; rec = [record() for _ in range(2000)]
    def add(leaf):
        global size
        L[0].append(leaf); k, i = 0, size
        while i & 1:
            if len(L) == k + 1: L.append([])
            L[k + 1].append(H(b"\x01" + L[k][i - 1] + L[k][i])); i >>= 1; k += 1
        size += 1
    def root(n=None):
        r = None
        for k, lv in enumerate(L):
            if (size >> k) & 1: x = lv[(size >> k) - 1]; r = x if r is None else H(b"\x01" + x + r)
        return r
    for x in rec: t = time.perf_counter(); add(H(b"\x00" + x)); sth = root() + size.to_bytes(8, "big"); s = Account.sign_message(encode_defunct(sth), acc.key).signature; f.write(x + s); f.flush(); os.fsync(f.fileno()); T.append(time.perf_counter() - t)
    out = dict(write_s=q(T), bytes_per_record=os.path.getsize("merkle.log") / len(rec), proof_bytes_1M=32 * 20); os.remove("merkle.log"); print(json.dumps(out)); json.dump(out, open("dist_merkle.json", "w")); sys.exit()
from web3 import Web3; from web3.middleware import geth_poa_middleware as poa
def conn(p): w = Web3(Web3.HTTPProvider(f"http://127.0.0.1:{p}", request_kwargs={"timeout": 5})); w.middleware_onion.inject(poa, layer=0); return w
fault = sys.argv[1] == "fault"; N = int(sys.argv[-1]); w = conn(8650); art = json.load(open("AuditLog.json"))["contracts"]["AuditLog.sol:AuditLog"]; C = w.eth.contract(abi=art["abi"], bytecode=art["bin"]); cid = 1337
def wait(h, lim=60):
    t = time.perf_counter()
    while time.perf_counter() - t < lim:
        try: return w.eth.get_transaction_receipt(h)
        except Exception: time.sleep(.02)
    raise TimeoutError
def sg(tx): return Account.sign_transaction(tx, acc.key).rawTransaction
base = dict(chainId=cid, gasPrice=0); r = wait(w.eth.send_raw_transaction(sg(C.constructor().build_transaction({**base, "from": acc.address, "nonce": 0, "gas": 1500000})))); c = w.eth.contract(r.contractAddress, abi=art["abi"])
data0 = lambda rec: c.encodeABI("append", [rec]); mk = lambda rec, n: sg({**base, "to": c.address, "value": 0, "data": data0(rec), "nonce": n, "gas": 250000}); n = 1
if fault:                                          # steady 2 records/s; the orchestrator kills and restarts validators and writes the times to fault_events.txt
    dur = float(sys.argv[2]); t0 = time.time(); sent = {}; done = {}; stop = [False]
    def watch():
        while not stop[0]:
            for h in [h for h in list(sent) if h not in done]:
                try: w2.eth.get_transaction_receipt(h); done[h] = time.time()
                except Exception: pass
            time.sleep(.05)
    w2 = conn(8650); th = threading.Thread(target=watch); th.start(); recs = []
    while time.time() - t0 < dur: x = record(); recs.append(x); h = w.eth.send_raw_transaction(mk(x, n)); n += 1; sent[h] = time.time(); time.sleep(max(0, len(sent) * .5 - (time.time() - t0)))
    te = time.time()
    while len(done) < len(sent) and time.time() - te < 240: time.sleep(.2)
    stop[0] = True; th.join(); ok = sum(c.functions.verify(i, x).call() for i, x in enumerate(recs[:c.functions.commitments and w.eth.get_transaction_count(acc.address) - 1]))
    json.dump(dict(N=N, sent=len(sent), committed=len(done), verified=int(ok), series=[(round(sent[h] , 3), round(done.get(h, 0), 3)) for h in sent]), open(f"dist_fault_{N}.json", "w")); print("fault", N, len(sent), len(done), ok); sys.exit()
W = []; rng = np.random.default_rng(0); peers = w.net.peer_count; vals = len(w.manager.request_blocking("qbft_getValidatorsByBlockNumber", ["latest"]))
for i in range(60): x = record(); t = time.perf_counter(); wait(w.eth.send_raw_transaction(mk(x, n))); W.append(time.perf_counter() - t); n += 1; time.sleep(float(rng.uniform(0, .5)))
out = dict(N=N, validators=vals, peers=peers, write_s=q(W), load=[]); S = requests.Session()
for rate in (100, 200, 400, 800):
    k = rate * 12; raw = [mk(record(False), n + i).hex() for i in range(k)]; n += k; sent, seen = {}, {}; b0 = w.eth.block_number; stop = [False]; B = max(1, rate // 10)
    def watch():
        b = b0
        while not stop[0]:
            try:
                if w3.eth.block_number > b: b += 1; now = time.perf_counter(); [seen.__setitem__(h.hex(), now) for h in w3.eth.get_block(b).transactions]
                else: time.sleep(.02)
            except Exception: time.sleep(.05)
    w3 = conn(8650); th = threading.Thread(target=watch); th.start(); t0 = time.perf_counter(); err = 0
    for a in range(0, k, B):
        d = t0 + a / rate - time.perf_counter()
        if d > 0: time.sleep(d)
        ts = time.perf_counter(); J = S.post("http://127.0.0.1:8650", json=[dict(jsonrpc="2.0", id=i, method="eth_sendRawTransaction", params=[x]) for i, x in enumerate(raw[a:a + B])]).json()
        for j in J:
            if "result" in j: sent[j["result"]] = ts
            else: err += 1
    te = time.perf_counter()
    while len(seen) < len(sent) and time.perf_counter() - te < 60: time.sleep(.05)
    stop[0] = True; th.join(); l = [seen[h] - sent[h] for h in sent if h in seen]; out["load"].append(dict(offered=rate, submitted_per_s=k / (te - t0), sent=k, errors=err, committed=len(l), committed_tps=len(l) / (max(seen.values()) - t0), latency_s=q(l))); print(out["load"][-1], flush=True)
    if err: break
json.dump(out, open(f"dist_{N}.json", "w")); print(json.dumps({k: v for k, v in out.items() if k != "load"}))
