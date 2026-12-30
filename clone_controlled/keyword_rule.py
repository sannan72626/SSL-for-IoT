"""Three-line keyword rule, no training. Also on the original test split."""
import json, pickle, numpy as np
from sklearn.metrics import classification_report, f1_score, accuracy_score, precision_recall_fscore_support as prf
from common import *
def rule(code):
    t = set(lex(code))
    if t & {"delegatecall", "callcode"}: return 1
    if "call" in t: return 0
    if t & {"now", "timestamp"}: return 3
    return 2
if __name__ == "__main__":
    code, y = load_labeled(); y = np.array(y); p = np.array([rule(c) for c in code]); np.save("results/oof/keyword.npy", np.eye(4)[p])
    print(classification_report(y, p, target_names=CLASSES, digits=4))
    te = pickle.load(open("data/labeled.pkl", "rb"))["split"][2]; q = prf(y[te], p[te], labels=range(4))
    out = {"all": dict(acc=accuracy_score(y, p), macroF1=f1_score(y, p, average="macro"), F1=prf(y, p, labels=range(4))[2].tolist()), "original_test": dict(acc=accuracy_score(y[te], p[te]), macroF1=float(q[2].mean()), F1=q[2].tolist())}
    json.dump(out, open("results/keyword_rule.json", "w"), indent=1); print(json.dumps(out["original_test"]))
