"""Zero-shot LLM baseline (Qwen2.5-Coder-7B-Instruct, 4-bit, served locally by Ollama). usage: llm.py sc4|curated|cgt [PORT]  -> results/llm_<set>.jsonl (resumable)
Comments are removed before prompting because they can name the flaw. sc4/curated: choose one of the four categories. cgt: is the contract exploitable by reentrancy, yes or no."""
import sys, os, re, json, time, zipfile, urllib.request, numpy as np
from common import *; from common import _C1, _C2
SET, PORT = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "11555"; MODEL = "qwen2.5-coder:7b"; LIM = 21000   # characters; keeps the prompt within 8,192 tokens
clean = lambda c: re.sub(r"\n\s*\n+", "\n", re.sub(r"[ \t]+", " ", _C2.sub(" ", _C1.sub(" ", c)))).strip()
if SET == "sc4": code, _ = load_labeled(); ids = list(range(len(code)))
elif SET == "curated": z = zipfile.ZipFile("data/curated.zip"); ids = sorted(n for n in z.namelist() if n.endswith(".sol")); code = [z.read(n).decode("utf-8", "ignore") for n in ids]
else: Q = np.load("data/cgt/meta.npz"); ids = [str(k) for k, l in zip(Q["ids"], Q["Y"]) if l[0] >= 0]; code = [open(f"data/cgt/source/{k}.sol", encoding="utf-8", errors="ignore").read() for k in ids]
if SET == "cgt": P = "You audit Solidity smart contracts. Decide whether the contract below contains an exploitable reentrancy vulnerability (SWC-107): an external call that lets an attacker re-enter before state is updated and profit from it. Answer yes or no.\n\n"; opt = ["yes", "no"]
else: P = "You audit Solidity smart contracts. The contract below has one main vulnerability. Choose the category that fits best:\nRE = reentrancy\nDE = dangerous delegatecall or callcode\nOF = integer overflow or underflow\nTP = timestamp dependency\n\n"; opt = CLASSES
F = f"results/llm_{SET}.jsonl"; done = {json.loads(l)["id"] for l in open(F)} if os.path.exists(F) else set(); t0 = time.time(); n = 0
with open(F, "a") as out:
    for i, c in zip(ids, code):
        if i in done: continue
        s = clean(c); b = dict(model=MODEL, stream=False, keep_alive="10m", messages=[dict(role="user", content=P + s[:LIM] + "\n\nAnswer in JSON.")], format=dict(type="object", properties=dict(answer=dict(type="string", enum=opt)), required=["answer"]), options=dict(temperature=0, seed=0, num_ctx=8192, num_predict=20))
        r = json.load(urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{PORT}/api/chat", json.dumps(b).encode(), {"Content-Type": "application/json"}), timeout=300))
        try: a = json.loads(r["message"]["content"])["answer"]
        except Exception: a = None
        out.write(json.dumps(dict(id=i, answer=a, truncated=len(s) > LIM, tokens=r.get("prompt_eval_count"), s=r["total_duration"] / 1e9)) + "\n"); out.flush(); n += 1
        if n % 200 == 0: print(SET, n, round((time.time() - t0) / n, 2), "s/contract", flush=True)
