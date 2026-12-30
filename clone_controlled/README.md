# Clone-controlled evaluation of smart contract vulnerability detectors

Code, clone clusters, fold assignments, out-of-fold predictions, and measurements.

**Data (not redistributed; place in `data/`):**
- `SC_4label.csv`: https://www.kaggle.com/datasets/tranduongminhdai/smart-contract-vulnerability-datset
- `smartbugs-wild.zip`: archive of https://github.com/smartbugs/smartbugs-wild (master)
- `curated.zip`: archive of https://github.com/smartbugs/smartbugs-curated (main)

**Environment:** Windows 11, Python 3.11, PyTorch 2.6 (CUDA), torch-geometric 2.7, scikit-learn 1.8, slither-analyzer 0.10.0, web3 6.20, psutil. The ledger test also needs Hyperledger Besu 26.12.1 and a Java 25 runtime unpacked in `ledger/bin/`.

**Order**
1. `getsolc.py`, `prep.py`, `overlap.py`, `encode.py`
2. `cfg.py labeled 9999 900`, `cfg.py unlabeled 8000 1500`
3. `keyword_rule.py`
4. `train.py <random|randomclean|disjoint> <seed> <models>`, e.g. `train.py disjoint 0 lr,cnn:sup,gnn:sup,hyb:sup`
5. `external.py`
6. `ledger/net.py gen`, `ledger/net.py start 4`, `ledger/bench.py besu 60`, `export_gnn.py`, `gateway.py 160`, `ledger/net.py stop`
7. `analyze.py`

**Files:** `data/meta.npz` holds labels `y` and clone-cluster ids (`g7`, `g8`, `g9` for Jaccard 0.7, 0.8, 0.9) in CSV row order. `data/overlap.npz` holds the similarity of each SmartBugs-Wild contract to its closest labeled contract. `results/oof/<protocol>_<seed>_<model>.npy` holds class probabilities (RE, DE, OF, TP); `*_fold.npy` holds the test fold of each contract.
