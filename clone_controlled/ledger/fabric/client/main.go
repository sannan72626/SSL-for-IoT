package main
// sequential writes, then open-loop load; same record size and rates as dist_bench.py
import ("crypto/rand";"crypto/x509";"encoding/json";"fmt";"math";mr "math/rand";"os";"path/filepath";"sort";"sync";"time"
"github.com/hyperledger/fabric-gateway/pkg/client";"github.com/hyperledger/fabric-gateway/pkg/hash";"github.com/hyperledger/fabric-gateway/pkg/identity";"google.golang.org/grpc";"google.golang.org/grpc/credentials")
func ck(e error) { if e != nil { panic(e) } }
func rd(g string) []byte { m, _ := filepath.Glob(g); b, e := os.ReadFile(m[0]); ck(e); return b }
type Q struct { N int `json:"n"`; Median, P95, Max float64 }
func q(v []float64) Q { sort.Float64s(v); if len(v) == 0 { return Q{} }; return Q{len(v), v[len(v)/2], v[int(math.Min(float64(len(v)-1), .95*float64(len(v))))], v[len(v)-1]} }
func rec() []byte { b := make([]byte, 182); rand.Read(b); return b }
func main() {
	u := "crypto-config/peerOrganizations/org1.test/"; pool := x509.NewCertPool(); pool.AppendCertsFromPEM(rd(u + "tlsca/*.pem"))
	conn, e := grpc.NewClient("dns:///JETSON_IP:8051", grpc.WithTransportCredentials(credentials.NewClientTLSFromCert(pool, "p0.org1.test"))); ck(e)
	c, e := identity.CertificateFromPEM(rd(u + "users/User1@org1.test/msp/signcerts/*.pem")); ck(e); id, e := identity.NewX509Identity("Org1MSP", c); ck(e); k, e := identity.PrivateKeyFromPEM(rd(u + "users/User1@org1.test/msp/keystore/*")); ck(e); sg, e := identity.NewPrivateKeySign(k); ck(e)
	gw, e := client.Connect(id, client.WithSign(sg), client.WithHash(hash.SHA256), client.WithClientConnection(conn), client.WithEndorseTimeout(30*time.Second), client.WithSubmitTimeout(30*time.Second), client.WithCommitStatusTimeout(90*time.Second)); ck(e); ct := gw.GetNetwork("audit").GetContract("audit")
	var W, V []float64; var R [][]byte
	for i := 0; i < 63; i++ { r := rec(); t := time.Now(); _, e := ct.Submit("append", client.WithBytesArguments(r)); ck(e); if i > 2 { W = append(W, time.Since(t).Seconds()); R = append(R, r) }; time.Sleep(time.Duration(mr.Float64() * 5e8)) }
	for _, r := range R { t := time.Now(); b, e := ct.Evaluate("verify", client.WithBytesArguments(r)); ck(e); if string(b) != "true" { panic("verify") }; V = append(V, time.Since(t).Seconds()) }
	R[0][40] ^= 1; b, _ := ct.Evaluate("verify", client.WithBytesArguments(R[0])); out := map[string]any{"write_s": q(W), "verify_s": q(V), "tamper_detected": string(b) == "false"}; L := []any{}
	for _, rate := range []int{100, 200, 400, 800} {
		n := rate * 12; var mu sync.Mutex; var wg sync.WaitGroup; var l []float64; errs := 0; msg := ""; t0 := time.Now(); var last time.Time; sem := make(chan struct{}, 4000)
		for i := 0; i < n; i++ { if d := time.Until(t0.Add(time.Duration(float64(i) / float64(rate) * 1e9))); d > 0 { time.Sleep(d) }; sem <- struct{}{}; wg.Add(1)
			go func() { defer wg.Done(); t := time.Now(); _, e := ct.Submit("append", client.WithBytesArguments(rec())); x := time.Now(); mu.Lock(); if e != nil { errs++; msg = e.Error() } else { l = append(l, x.Sub(t).Seconds()); if x.After(last) { last = x } }; mu.Unlock(); <-sem }() }
		sub := float64(n) / time.Since(t0).Seconds(); wg.Wait(); L = append(L, map[string]any{"offered": rate, "submitted_per_s": sub, "sent": n, "errors": errs, "err": msg, "committed": len(l), "committed_tps": float64(len(l)) / last.Sub(t0).Seconds(), "latency_s": q(l)}); j, _ := json.Marshal(L[len(L)-1]); fmt.Println(string(j)); if errs > n/20 { break } }
	out["load"] = L; j, _ := json.MarshalIndent(out, "", " "); os.WriteFile("fabric.json", j, 0644); j, _ = json.Marshal(out["write_s"]); fmt.Println(string(j))
}
