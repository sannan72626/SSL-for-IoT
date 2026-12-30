"""net.py gen|start N|stop : local Besu QBFT network, 4 validators, 1 s block period, zero gas price (one host)."""
import sys, json, os, subprocess, glob, time, shutil
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); J = glob.glob("bin/jdk*/bin/java.exe")[0]; CP = glob.glob("bin/besu-*/lib")[0] + "/*"
def besu(args, heap): return [J, f"-Xmx{heap}", "-Xss512k", "-XX:+UseSerialGC", "-XX:TieredStopAtLevel=1", "--enable-native-access=ALL-UNNAMED", "-cp", CP, "org.hyperledger.besu.Besu"] + args
if sys.argv[1] == "gen":
    shutil.rmtree("netdata", ignore_errors=True)
    g = {"genesis": {"config": {"chainId": 1337, "berlinBlock": 0, "londonBlock": 0, "zeroBaseFee": True, "contractSizeLimit": 1000000, "qbft": {"blockperiodseconds": 1, "epochlength": 30000, "requesttimeoutseconds": 4}},
        "nonce": "0x0", "timestamp": "0x0", "gasLimit": "0x3b9aca00", "difficulty": "0x1", "mixHash": "0x63746963616c2062797a616e74696e65206661756c7420746f6c6572616e6365", "coinbase": "0x" + "0" * 40, "alloc": {}}, "blockchain": {"nodes": {"generate": True, "count": 4}}}
    json.dump(g, open("qbft.json", "w")); r = subprocess.run(besu(["operator", "generate-blockchain-config", "--config-file=qbft.json", "--to=netdata", "--private-key-file-name=key"], "256m"), capture_output=True, text=True); print(r.stdout[-300:], r.stderr[-300:])
    for i, d in enumerate(sorted(glob.glob("netdata/keys/*"))): os.makedirs(f"netdata/n{i}"); shutil.copy(d + "/key", f"netdata/n{i}/key"); shutil.copy(d + "/key.pub", f"netdata/n{i}/key.pub")
elif sys.argv[1] == "start":
    pub = [open(f"netdata/n{i}/key.pub").read().strip()[2:] for i in range(4)]; pids = []; nodes = [f"enode://{p}@127.0.0.1:{30310+i}" for i, p in enumerate(pub)]
    for i in range(4): json.dump([x for j, x in enumerate(nodes) if j != i], open(f"netdata/n{i}/static-nodes.json", "w"))
    for i in range(int(sys.argv[3]) if len(sys.argv) > 3 else 0, int(sys.argv[2])):
        a = [f"--data-path=netdata/n{i}", f"--node-private-key-file=netdata/n{i}/key", "--genesis-file=netdata/genesis.json", "--rpc-http-enabled", "--rpc-http-host=127.0.0.1", f"--rpc-http-port={8550+i}", "--rpc-http-api=ETH,NET,QBFT,TXPOOL,WEB3", "--p2p-host=127.0.0.1", "--p2p-interface=127.0.0.1", f"--p2p-port={30310+i}", "--min-gas-price=0", "--profile=ENTERPRISE", "--sync-mode=FULL", "--data-storage-format=FOREST", "--host-allowlist=*"]
        pids.append(subprocess.Popen(besu(a, "224m"), stdout=open(f"netdata/n{i}.log", "w"), stderr=subprocess.STDOUT, creationflags=0x8 | 0x200, close_fds=True).pid)
    old = json.load(open("netdata/pids.json")) if os.path.exists("netdata/pids.json") else []; json.dump(old + pids, open("netdata/pids.json", "w")); print(pids)
else:
    for p in json.load(open("netdata/pids.json")): subprocess.run(["taskkill", "/F", "/PID", str(p)], capture_output=True)
    os.remove("netdata/pids.json")
