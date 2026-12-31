import os
H = ["JETSON_IP", "PI_IP"]; O = lambda i: f"crypto-config/ordererOrganizations/ord.test/orderers/o{i}.ord.test"
pol = lambda m, extra="": f"""{{Readers: {{Type: Signature, Rule: "OR('{m}.member')"}}, Writers: {{Type: Signature, Rule: "OR('{m}.member')"}}, Admins: {{Type: Signature, Rule: "OR('{m}.admin')"}}{extra}}}"""
imp = '{Readers: {Type: ImplicitMeta, Rule: "ANY Readers"}, Writers: {Type: ImplicitMeta, Rule: "ANY Writers"}, Admins: {Type: ImplicitMeta, Rule: "ANY Admins"}%s}'
cm = "\n".join(f"          - {{ID: {i+1}, Host: {H[i%2]}, Port: {7050+10*i}, MSPID: OrdererMSP, Identity: {O(i)}/msp/signcerts/o{i}.ord.test-cert.pem, ClientTLSCert: {O(i)}/tls/server.crt, ServerTLSCert: {O(i)}/tls/server.crt}}" for i in range(4))
open("configtx.yaml", "w").write(f"""Profiles:
  Audit:
    Capabilities: {{V3_0: true}}
    Policies: {imp % ''}
    Orderer:
      OrdererType: BFT
      BatchTimeout: 1s
      BatchSize: {{MaxMessageCount: 2000, AbsoluteMaxBytes: 99 MB, PreferredMaxBytes: 4 MB}}
      SmartBFT: {{RequestBatchMaxCount: 2000, RequestBatchMaxInterval: 1s, RequestForwardTimeout: 2s, RequestComplainTimeout: 20s, RequestAutoRemoveTimeout: 3m0s, ViewChangeResendInterval: 5s, ViewChangeTimeout: 20s, LeaderHeartbeatTimeout: 1m0s, CollectTimeout: 1s, IncomingMessageBufferSize: 20000, RequestPoolSize: 100000, LeaderHeartbeatCount: 10}}
      ConsenterMapping:
{cm}
      Organizations:
        - {{Name: OrdererOrg, ID: OrdererMSP, MSPDir: crypto-config/ordererOrganizations/ord.test/msp, Policies: {pol('OrdererMSP')}, OrdererEndpoints: [{', '.join(f'"{H[i%2]}:{7050+10*i}"' for i in range(4))}]}}
      Policies: {imp % ', BlockValidation: {Type: ImplicitMeta, Rule: "ANY Writers"}'}
      Capabilities: {{V2_0: true}}
    Application:
      Organizations:
        - {{Name: Org1, ID: Org1MSP, MSPDir: crypto-config/peerOrganizations/org1.test/msp, Policies: {pol('Org1MSP', ''', Endorsement: {Type: Signature, Rule: "OR('Org1MSP.peer')"}''')}}}
      Policies: {imp % ', LifecycleEndorsement: {Type: ImplicitMeta, Rule: "ANY Endorsement"}, Endorsement: {Type: ImplicitMeta, Rule: "ANY Endorsement"}'}
      Capabilities: {{V2_5: true}}
""")
