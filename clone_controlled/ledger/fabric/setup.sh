# setup.sh join|install|approve IDX
cd ~/edgebench/fabric; I=$2; IP=(JETSON_IP PI_IP); T=$PWD/crypto-config/peerOrganizations/org1.test
export FABRIC_CFG_PATH=$PWD/config FABRIC_LOGGING_SPEC=error CORE_PEER_ADDRESS=${IP[$I]}:8051 CORE_PEER_LOCALMSPID=Org1MSP CORE_PEER_TLS_ENABLED=true CORE_PEER_TLS_ROOTCERT_FILE=$T/peers/p$I.org1.test/tls/ca.crt CORE_PEER_MSPCONFIGPATH=$T/users/Admin@org1.test/msp
OC=$PWD/crypto-config/ordererOrganizations/ord.test/orderers/o0.ord.test/tls/ca.crt; O="-o JETSON_IP:7050 --tls --cafile $OC"
case $1 in
join) bin/peer channel join -b audit.block;;
install) mkdir -p pk; cd pk; echo '{"address":"127.0.0.1:9999","dial_timeout":"10s","tls_required":false}' > connection.json; echo '{"type":"ccaas","label":"audit"}' > metadata.json
 [ -f ../audit.tgz ] || { tar czf code.tar.gz connection.json; tar czf ../audit.tgz metadata.json code.tar.gz; }; cd ..; bin/peer lifecycle chaincode install audit.tgz
 ID=$(bin/peer lifecycle chaincode calculatepackageid audit.tgz); CCID=$ID ADDR=127.0.0.1:9999 setsid nohup ./cc.bin > log/cc.log 2>&1 < /dev/null & echo $! > run/cc.pid; sleep 1;;
approve) ID=$(bin/peer lifecycle chaincode calculatepackageid audit.tgz)
 bin/peer lifecycle chaincode approveformyorg $O -C audit -n audit -v 1 --sequence 1 --package-id $ID && bin/peer lifecycle chaincode commit $O -C audit -n audit -v 1 --sequence 1 --peerAddresses $CORE_PEER_ADDRESS --tlsRootCertFiles $CORE_PEER_TLS_ROOTCERT_FILE; bin/peer lifecycle chaincode querycommitted -C audit;;
esac
