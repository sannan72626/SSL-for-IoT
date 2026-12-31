. ./boards.env; cd "$EX"
b(){ for r in 1 2 3 4 5; do for k in 1 2 4; do ssh $O -o ExitOnForwardFailure=yes -o ServerAliveInterval=20 -R 8550:127.0.0.1:8550 $1 "cd ~/edgebench && venv/bin/python edge_gateway.py ${2}_r$r $k 2>&1 | tail -1"; done; done; scp -q $O "$1:~/edgebench/out_${2}_r*.json" results/edge/; }
b $JE jetson > results/log_edge_jetson.txt 2>&1 & b $PI rpi5 > results/log_edge_rpi5.txt 2>&1 & wait; $PY ledger/net.py stop; echo done
