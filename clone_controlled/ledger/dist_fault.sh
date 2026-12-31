. ./dist_run.sh
run(){ N=$1; K1="$2"; K2="$3"; V=$(seq -s' ' 0 $((N-1))); for H in $JE $PI; do ssh $O $H "rm -rf ~/edgebench/dist/n$N/v*/{database,caches,DATABASE_METADATA.json,VERSION_METADATA.json,besu.networks,besu.ports}"; done
up $N "$V"; sleep 40; ssh $O $JE "rm -f ~/edgebench/fault_events.txt; cd ~/edgebench && venv/bin/python dist_bench.py fault 125 $N 2>&1 | tail -3" & B=$!
ev(){ ssh $O $JE "echo \"$1 \$(date +%s.%N)\" >> ~/edgebench/fault_events.txt"; }
sleep 30; down "$K1"; ev "kill_f"; sleep 35; down "$K2"; ev "kill_f+1"; sleep 20; up $N "$K2"; ev "restart"; wait $B; down "$V"; ssh $O $JE "cat ~/edgebench/fault_events.txt" > ../results/dist_events_$N.txt; }
[ "$1" = 7 ] || run 4 "3" "1"; run 7 "3 5" "1"; scp -q $O "$JE:~/edgebench/dist_fault_*.json" ../results/
