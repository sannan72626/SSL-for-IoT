"""bench.py besu|purechain|purechain_besu : write/read latency; besu only: open-loop load + storage growth. -> ../results/ledger_<name>.json"""
import sys, json, os, time, threading, warnings; warnings.filterwarnings("ignore")
import numpy as np, requests
from web3 import Web3; from web3.middleware import geth_poa_middleware as poa
from eth_account import Account; from eth_account.messages import encode_defunct
name = sys.argv[1]; URL = {"besu": "http://127.0.0.1:8550", "purechain": "https://purechainnode.com", "purechain_besu": "http://54.151.126.112:28550"}[name]; POLL = .1 if name == "purechain_besu" else .02   # public limit: 20 requests/s
w = Web3(Web3.HTTPProvider(URL, request_kwargs={"timeout": 20})); w.middleware_onion.inject(poa, layer=0); cid = w.eth.chain_id
acc = Account.create(); art = json.load(open("AuditLog.json"))["contracts"]["AuditLog.sol:AuditLog"]; C = w.eth.contract(abi=art["abi"], bytecode=art["bin"])   # throwaway key, never stored
def record(i):                                               # 182-byte record of Section III-F, synthetic hashes
    b = os.urandom(32) + os.urandom(8) + b"\x01" + os.urandom(32) + (1).to_bytes(4, "big") + os.urandom(32) + int(time.time()).to_bytes(8, "big")
    return b + Account.sign_message(encode_defunct(b), acc.key).signature
def wait(h, lim=30):
    t = time.perf_counter()
    while time.perf_counter() - t < lim:
        try: return w.eth.get_transaction_receipt(h)
        except Exception: time.sleep(POLL)
    raise TimeoutError(h.hex())
def send(tx): return w.eth.send_raw_transaction(Account.sign_transaction(tx, acc.key).rawTransaction)
base = dict(chainId=cid, gasPrice=0)
r = wait(send(C.constructor().build_transaction({**base, "from": acc.address, "nonce": 0, "gas": 1500000}))); assert r.status == 1; c = w.eth.contract(r.contractAddress, abi=art["abi"])
def tx(rec, n): return c.functions.append(rec).build_transaction({**base, "from": acc.address, "nonce": n, "gas": 250000})
q = lambda v: dict(n=len(v), median=float(np.median(v)), p95=float(np.percentile(v, 95)), min=float(min(v)), max=float(max(v)))
W, G, R, recs = [], [], [], []; n = 1; rng = np.random.default_rng(0)
for i in range(int(sys.argv[2])):
    x = record(i); recs.append(x); t = time.perf_counter(); z = wait(send(tx(x, n))); W.append(time.perf_counter() - t); assert z.status == 1; G.append(z.gasUsed); n += 1; time.sleep(float(rng.uniform(0, .5)))
for i, x in enumerate(recs): t = time.perf_counter(); assert c.functions.verify(i, x).call(); R.append(time.perf_counter() - t); time.sleep(POLL if POLL > .05 else 0)
bad = bytearray(recs[0]); bad[40] ^= 1; assert not c.functions.verify(0, bytes(bad)).call()
out = dict(client=w.client_version, date=time.strftime("%Y-%m-%d"), contract=r.contractAddress, record_bytes=len(recs[0]), write_s=q(W), verify_s=q(R), gas=q(G), tamper_detected=True, poll_s=POLL, rtt_s=q([(lambda t: (w.eth.block_number, time.perf_counter() - t, time.sleep(POLL if POLL > .05 else 0))[1])(time.perf_counter()) for _ in range(20)]))
if name == "besu":
    size = lambda: sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk("netdata/n0") for f in fs)
    s0 = size(); n0 = n; out["load"] = []; S = requests.Session()
    for rate in (25, 50, 100, 200):
        k = rate * 12; raw = [Account.sign_transaction(tx(record(i), n + i), acc.key).rawTransaction.hex() for i in range(k)]; n += k; sent, seen, errs = {}, {}, 0; b0 = w.eth.block_number; t0 = time.perf_counter(); stop = [False]
        def watch():
            b = b0
            while not stop[0]:
                if w.eth.block_number > b: b += 1; now = time.perf_counter(); [seen.__setitem__(h.hex(), now) for h in w.eth.get_block(b).transactions]
                else: time.sleep(.02)
        th = threading.Thread(target=watch); th.start()
        for i, x in enumerate(raw):
            d = t0 + i / rate - time.perf_counter()
            if d > 0: time.sleep(d)
            ts = time.perf_counter(); j = S.post(URL, json=dict(jsonrpc="2.0", id=1, method="eth_sendRawTransaction", params=[x])).json()
            if "result" in j: sent[j["result"]] = ts
            else: errs += 1
        te = time.perf_counter()
        while len(seen) < len(sent) and time.perf_counter() - te < 25: time.sleep(.05)
        stop[0] = True; th.join(); l = [seen[h] - sent[h] for h in sent if h in seen]
        out["load"].append(dict(offered=rate, achieved_submit=k / (te - t0), committed=len(l), sent=k, errors=errs, committed_tps=len(l) / (max(seen.values()) - t0), latency_s=q(l))); print(out["load"][-1], flush=True)
    time.sleep(3); out["storage_bytes_per_record"] = (size() - s0) / (n - n0); out["validators"] = len(w.manager.request_blocking("qbft_getValidatorsByBlockNumber", ["latest"]))
json.dump(out, open(f"../results/ledger_{name}.json", "w"), indent=1); print(json.dumps({k: v for k, v in out.items() if k != "load"}))
