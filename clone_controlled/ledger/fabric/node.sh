# node.sh start|stop IDX   (IDX 0 = Jetson: orderers 0,2 peer 0; 1 = Pi: orderers 1,3 peer 1). Runs in ~/edgebench/fabric.
cd ~/edgebench/fabric; I=$2; IP=(JETSON_IP PI_IP); mkdir -p run log
if [ "$1" = stop ]; then for f in run/*.pid; do [ -f "$f" ] && kill $(cat $f) 2>/dev/null; rm -f $f; done; exit; fi
export FABRIC_CFG_PATH=$PWD/config FABRIC_LOGGING_SPEC=warn; T=crypto-config
for n in $I $((I+2)); do D=$PWD/$T/ordererOrganizations/ord.test/orderers/o$n.ord.test; S=$PWD/data/o$n; mkdir -p $S
env ORDERER_GENERAL_LISTENADDRESS=0.0.0.0 ORDERER_GENERAL_LISTENPORT=$((7050+10*n)) ORDERER_GENERAL_LOCALMSPID=OrdererMSP ORDERER_GENERAL_LOCALMSPDIR=$D/msp ORDERER_GENERAL_BOOTSTRAPMETHOD=none \
 ORDERER_GENERAL_TLS_ENABLED=true ORDERER_GENERAL_TLS_PRIVATEKEY=$D/tls/server.key ORDERER_GENERAL_TLS_CERTIFICATE=$D/tls/server.crt ORDERER_GENERAL_TLS_ROOTCAS=[$D/tls/ca.crt] \
 ORDERER_GENERAL_CLUSTER_CLIENTCERTIFICATE=$D/tls/server.crt ORDERER_GENERAL_CLUSTER_CLIENTPRIVATEKEY=$D/tls/server.key ORDERER_GENERAL_CLUSTER_ROOTCAS=[$D/tls/ca.crt] \
 ORDERER_CHANNELPARTICIPATION_ENABLED=true ORDERER_ADMIN_LISTENADDRESS=127.0.0.1:$((7053+10*n)) ORDERER_OPERATIONS_LISTENADDRESS=127.0.0.1:$((9440+n)) \
 ORDERER_FILELEDGER_LOCATION=$S/ledger ORDERER_CONSENSUS_WALDIR=$S/wal ORDERER_CONSENSUS_SNAPDIR=$S/snap setsid nohup bin/orderer > log/o$n.log 2>&1 < /dev/null & echo $! > run/o$n.pid; done
D=$PWD/$T/peerOrganizations/org1.test/peers/p$I.org1.test
env CORE_PEER_ID=p$I CORE_PEER_ADDRESS=${IP[$I]}:8051 CORE_PEER_LISTENADDRESS=0.0.0.0:8051 CORE_PEER_CHAINCODELISTENADDRESS=127.0.0.1:8052 CORE_PEER_GOSSIP_EXTERNALENDPOINT=${IP[$I]}:8051 CORE_PEER_GOSSIP_BOOTSTRAP=${IP[$((1-I))]}:8051 \
 CORE_PEER_LOCALMSPID=Org1MSP CORE_PEER_MSPCONFIGPATH=$D/msp CORE_PEER_TLS_ENABLED=true CORE_PEER_TLS_CERT_FILE=$D/tls/server.crt CORE_PEER_TLS_KEY_FILE=$D/tls/server.key CORE_PEER_TLS_ROOTCERT_FILE=$D/tls/ca.crt \
 CORE_PEER_FILESYSTEMPATH=$PWD/data/p$I CORE_LEDGER_SNAPSHOTS_ROOTDIR=$PWD/data/p$I/snap CORE_PEER_LIMITS_CONCURRENCY_GATEWAYSERVICE=5000 CORE_PEER_LIMITS_CONCURRENCY_ENDORSERSERVICE=5000 CORE_VM_ENDPOINT= CORE_OPERATIONS_LISTENADDRESS=127.0.0.1:9450 setsid nohup bin/peer node start > log/p$I.log 2>&1 < /dev/null & echo $! > run/p$I.pid
sleep 4; for n in $I $((I+2)); do bin/osnadmin channel join --channelID audit --config-block audit.block -o 127.0.0.1:$((7053+10*n)) | head -3; done
