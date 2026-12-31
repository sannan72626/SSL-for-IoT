package main
import ("crypto/sha256";"encoding/hex";"fmt";"os";"github.com/hyperledger/fabric-chaincode-go/v2/shim";pb "github.com/hyperledger/fabric-protos-go-apiv2/peer")
type A struct{}
func (A) Init(shim.ChaincodeStubInterface) *pb.Response { return shim.Success(nil) }
func (A) Invoke(s shim.ChaincodeStubInterface) *pb.Response {
	a := s.GetArgs()
	switch string(a[0]) {
	case "append": // key = record hash, value = full 182-byte record; an existing key is never overwritten
		h := sha256.Sum256(a[1]); k := hex.EncodeToString(h[:]); v, e := s.GetState(k); if e != nil { return shim.Error(e.Error()) }; if v != nil { return shim.Error("exists") }
		if e := s.PutState(k, a[1]); e != nil { return shim.Error(e.Error()) }; return shim.Success([]byte(k))
	case "verify":
		h := sha256.Sum256(a[1]); v, _ := s.GetState(hex.EncodeToString(h[:])); return shim.Success([]byte(fmt.Sprint(v != nil && string(v) == string(a[1]))))
	}
	return shim.Error("unknown")
}
func main() { s := &shim.ChaincodeServer{CCID: os.Getenv("CCID"), Address: os.Getenv("ADDR"), CC: A{}, TLSProps: shim.TLSProperties{Disabled: true}}; if e := s.Start(); e != nil { panic(e) } }
