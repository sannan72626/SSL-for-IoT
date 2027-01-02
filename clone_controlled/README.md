# Clone-controlled evaluation of smart contract vulnerability detectors

Code, clone clusters, fold assignments, out-of-fold predictions, and measurements.

**Data (not redistributed; place in `data/`):**
- `SC_4label.csv`: https://www.kaggle.com/datasets/tranduongminhdai/smart-contract-vulnerability-datset
- `smartbugs-wild.zip`: archive of https://github.com/smartbugs/smartbugs-wild (master)
- `curated.zip`: archive of https://github.com/smartbugs/smartbugs-curated (main)
- `cgt/source/` and `cgt/consolidated.csv`: Consolidated Ground Truth, https://github.com/gsalzer/cgt
- `smartbugs_results_wild.json`: tool outputs from https://github.com/smartbugs/smartbugs-results, prepared by `static_tools.py`

**Environment:** Windows 11, Python 3.11, PyTorch 2.6 (CUDA), torch-geometric 2.7, scikit-learn 1.8, slither-analyzer 0.10.0, web3 6.20, psutil. The ledger test also needs Hyperledger Besu 26.12.1 and a Java 25 runtime unpacked in `ledger/bin/`.

**Order**
1. `getsolc.py`, `prep.py`, `overlap.py`, `encode.py`
2. `cfg.py labeled 9999 900`, `cfg.py unlabeled 8000 1500`
3. `keyword_rule.py`
4. `train.py <random|randomclean|disjoint> <seed> <models>`, e.g. `train.py disjoint 0 lr,cnn:sup,gnn:sup,hyb:sup`
5. `external.py`
6. Second round: `cfg2.py`, `ablate.py`, `cgt.py`, `robust.py`, `robust_eval.py`, `static_tools.py`, `coverage.py`, `transformer.py`, `transformer_win.py`, `llm.py`, `diagnostics.py`. The docstring at the top of each file gives its arguments. `llm.py` needs a local Ollama server with `qwen2.5-coder:7b`.
7. `ledger/net.py gen`, `ledger/net.py start 4`, `ledger/bench.py besu 60` (also `purechain` and `purechain_besu`), `export_gnn.py`, `gateway.py 160` (run five times, copying `results/gateway.json` to `results/gateway_r1.json` to `_r5.json`), `ledger/net.py stop`
8. Proposed detector: `prune.py <workers>`, `prune_stats.py`, then `full.py <cv|robust|transfer|native> <seed>` for seeds 0 to 2 and `full.py export 0` (writes `results/full.pt`). `gateway_full.py 160 <run>` measures the workstation and `edge_full.sh` measures both boards and then the workstation, five repeats each. `example.py` and `erranalysis.py` give the running example and the error analysis.
9. `analyze.py`, `diagnostics.py`, `tables.py`, then `paper.py`. They write `../numbers.tex`, `../numbers2.tex`, and `../numbers3.tex`, which hold the numbers in the tables and most of those in the text.

**Files:** `data/meta.npz` holds labels `y` and clone-cluster ids (`g7`, `g8`, `g9` for Jaccard 0.7, 0.8, 0.9) in CSV row order. `data/overlap.npz` holds the similarity of each SmartBugs-Wild contract to its closest labeled contract. `results/oof/<protocol>_<seed>_<model>.npy` holds class probabilities (RE, DE, OF, TP); `*_fold.npy` holds the test fold of each contract.

**Edge boards (Jetson Orin Nano, Raspberry Pi 5):** `edge_gateway.py <name> <workers>` runs on the board in `~/edgebench` with Python 3.10 and `edge_requirements.txt`.
1. Copy `edge_gateway.py`, `cfg.py`, `common.py`, `jobs.json`, `results/gnn.pt`, and `ledger/AuditLog.json` to the folder. `jobs.json` is a list of `[row, source]` pairs for the 160 contracts drawn in `gateway.py`: `np.random.default_rng(1).choice(2217, 160, replace=False)`.
2. Put the official Linux x86-64 compilers at `solc/<version>/solc.bin`. Next to each, add an executable `solc.exe` shell script that calls it through `qemu-x86_64` (QEMU user mode; 6.2 on the Jetson, 10.0 on the Pi). Version 0.7.6 is dynamically linked and did not run on either board.
3. Start the ledger on the validator host and open `ssh -R 8550:127.0.0.1:8550 <board>`.

`edge_full.py` is the same test for the proposed detector. It also needs `prune.py` and `results/full.pt` on the board.

Results are in `results/edge/` (`full_*` for the proposed detector, `out_*` for the earlier CFG-GNN). Power is recorded only on the Jetson. The Windows build of solc 0.4.15 identifies itself as a prerelease and rejects `pragma solidity 0.4.15`, so one of the 160 contracts is analyzed on the boards but not on Windows.

**Ledgers on two boards:** `ledger/dist_*` and `ledger/fabric/` deploy Besu and Hyperledger Fabric 3.1.6. Addresses are written as `JETSON_IP` and `PI_IP`; replace them with your own. The shell scripts read `boards.env`, which must set `O` (ssh options), `JE` and `PI` (`user@host` of the boards), `EX` (this folder), and `PY` (Python). Keys are generated locally and are not in the repository.

**More result files:** `results/llm_*.jsonl` (LLM answers), `results/cgt*.json` (independent labels, transfer and native training), `results/robust*.json` (evasion), `results/dist_*.json` and `results/fabric.json` (ledger load and failures), `results/edge/out_<board>_r<n>_<workers>.json` (five repeats). A `4k` in a name means 4,096 input tokens. `codebertwin` is CodeBERT over up to eight windows. GraphCodeBERT was given tokens only, without data-flow input.
