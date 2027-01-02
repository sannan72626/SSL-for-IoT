. ./boards.env; cd "$EX"
for h in $PI $JE; do scp -q $O edge_full.py prune.py common.py cfg.py results/full.pt $h:~/edgebench/ & done; wait
Q(){ curl -s -m 3 -X POST -H "Content-Type: application/json" -d "{\"jsonrpc\":\"2.0\",\"method\":\"eth_blockNumber\",\"params\":[],\"id\":1}" http://127.0.0.1:8550; }
[ -n "$(Q)" ] || $PY ledger/net.py start 4 || exit 1
until a=$(Q); [ -n "$a" ]; do sleep 2; done; until b_=$(Q); [ "$b_" != "$a" ]; do sleep 1; done; echo ledger ready
b(){ for r in 1 2 3 4 5; do for k in 1 2 4; do timeout 900 ssh $O -o ExitOnForwardFailure=yes -o ServerAliveInterval=20 -R 8550:127.0.0.1:8550 $1 "cd ~/edgebench && if pgrep -f '[e]dgebench/venv/bin/python' >/dev/null; then echo LEFTOVER WORKER; else timeout 840 venv/bin/python edge_full.py ${2}_r$r $k 2>&1 | tail -1; fi" || echo "FAILED r$r k$k"; done; done; scp -q $O "$1:~/edgebench/full_${2}_r*.json" results/edge/; }
b $JE jetson > results/log_efull_jetson.txt 2>&1 & b $PI rpi5 > results/log_efull_rpi5.txt 2>&1 & wait
for r in 1 2 3 4 5; do $PY -W ignore gateway_full.py 160 $r; done > results/log_gwfull.txt 2>&1
$PY ledger/net.py stop; echo done
