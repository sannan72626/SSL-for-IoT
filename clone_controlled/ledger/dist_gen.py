"""dist_gen.py N : QBFT config for N validators placed alternately on two boards -> dist/n<N>/  (addresses from env HOSTS=ip1,ip2)"""
import sys, json, os, subprocess, glob, shutil
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); J = glob.glob("bin/jdk*/bin/java.exe")[0]; CP = glob.glob("bin/besu-*/lib")[0] + "/*"; N = int(sys.argv[1]); H = os.environ["HOSTS"].split(","); d = f"dist/n{N}"
shutil.rmtree(d, ignore_errors=True); os.makedirs("dist", exist_ok=True); g = json.load(open("qbft.json")); g["blockchain"]["nodes"]["count"] = N; json.dump(g, open(f"dist/q{N}.json", "w"))
r = subprocess.run([J, "-Xmx256m", "--enable-native-access=ALL-UNNAMED", "-cp", CP, "org.hyperledger.besu.Besu", "operator", "generate-blockchain-config", f"--config-file=dist/q{N}.json", f"--to={d}", "--private-key-file-name=key"], capture_output=True, text=True)
E = []
for i, k in enumerate(sorted(glob.glob(d + "/keys/*"))): os.makedirs(f"{d}/v{i}"); [shutil.copy(f"{k}/{x}", f"{d}/v{i}/{x}") for x in ("key", "key.pub")]; E.append(f"enode://{open(k + '/key.pub').read().strip()[2:]}@{H[i % len(H)]}:{30410 + i}")
for i in range(N): json.dump([x for j, x in enumerate(E) if j != i], open(f"{d}/v{i}/static-nodes.json", "w"))
shutil.rmtree(d + "/keys"); print(N, len(E), r.stderr[-200:])
