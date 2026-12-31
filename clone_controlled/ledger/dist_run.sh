. ./boards.env
up(){ local P=""; for i in $2; do if [ $((i%2)) = 0 ]; then ssh $O $JE "~/edgebench/node.sh start $1 $i JETSON_IP" & P="$P $!"; else ssh $O $PI "~/edgebench/node.sh start $1 $i PI_IP" & fi; P="$P $!"; done; wait $P; }
down(){ local P=""; for i in $1; do if [ $((i%2)) = 0 ]; then ssh $O $JE "~/edgebench/node.sh stop $i" & P="$P $!"; else ssh $O $PI "~/edgebench/node.sh stop $i" & fi; P="$P $!"; done; wait $P; }
