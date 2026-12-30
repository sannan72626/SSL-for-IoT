import json, subprocess, hashlib, zipfile, io, os
from concurrent.futures import ThreadPoolExecutor
os.makedirs("solc", exist_ok=True)
if not os.path.exists("solc/list.json"): subprocess.run(["curl", "-sSfL", "-o", "solc/list.json", "https://binaries.soliditylang.org/windows-amd64/list.json"], check=True)
L = json.load(open("solc/list.json")); by = {b["version"]: b for b in L["builds"] if not b.get("prerelease")}
want = [f"0.4.{i}" for i in (4, 8, *range(10, 27))] + ["0.5.17", "0.6.12", "0.7.6", "0.8.30"]
def get(v):
    b = by.get(v)
    if not b: return v, "absent"
    d = subprocess.run(["curl","-sSfL","-m","100","https://binaries.soliditylang.org/windows-amd64/"+b["path"]],capture_output=True,check=True).stdout
    if hashlib.sha256(d).hexdigest() != b["sha256"][2:]: return v, "BAD HASH"
    os.makedirs(f"solc/{v}", exist_ok=True)
    if b["path"].endswith(".zip"): zipfile.ZipFile(io.BytesIO(d)).extractall(f"solc/{v}")
    else: open(f"solc/{v}/solc.exe", "wb").write(d)
    return v, os.path.exists(f"solc/{v}/solc.exe")
print(list(ThreadPoolExecutor(8).map(get, want)))
