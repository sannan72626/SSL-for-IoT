"""usage: transformer.py HF_MODEL TAG protocol seed epochs [max_folds]   Fine-tuned code transformer on the same folds, validation split and selection rule as train.py.
Input: code without comments, first 512 subword tokens. Writes results/oof/<protocol>_<seed>_<TAG>.npy (resumable per fold)."""
import sys, os, time, json, warnings; warnings.filterwarnings("ignore"); os.environ["TOKENIZERS_PARALLELISM"] = "false"; os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
import numpy as np, torch, torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import f1_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup, logging as hl; hl.set_verbosity_error()
from common import load_labeled, _C1, _C2
name, tag, proto, seed, EP = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]); mf = int(sys.argv[6]) if len(sys.argv) > 6 else 5; D = "cuda"
code, _ = load_labeled(); M = np.load("data/meta.npz"); y, g = M["y"], M["g8"]; dis = proto == "disjoint"; K = StratifiedGroupKFold if dis else StratifiedKFold; ix = np.arange(len(y))
tk = AutoTokenizer.from_pretrained(name); q = tk([" ".join(_C2.sub(" ", _C1.sub(" ", c)).split()) for c in code], truncation=True, max_length=512, padding="max_length", return_tensors="pt"); I, A, Y = q["input_ids"].to(D), q["attention_mask"].to(D), torch.tensor(y, device=D)
part = f"results/oof/part_{proto}_{seed}_{tag}.npz"; st = dict(np.load(part)) if os.path.exists(part) else dict(P=np.zeros((len(y), 4), np.float32), done=np.zeros(5, bool), best=np.zeros(5, int))
def prob(m, idx):
    m.eval(); o = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(idx), 32): b = torch.tensor(idx[i:i+32], device=D); w = int(A[b].sum(1).max()); o.append(m(input_ids=I[b, :w], attention_mask=A[b, :w]).logits.float().softmax(1))
    return torch.cat(o).cpu().numpy()
t0 = time.time()
for f, (tr, te) in enumerate(K(5, shuffle=True, random_state=seed).split(ix, y, g)):
    if st["done"][f] or f >= mf: continue
    a, b = next(K(8, shuffle=True, random_state=seed + 100).split(tr, y[tr], g[tr])); va, tr = tr[b], tr[a]
    if dis: assert not (set(g[te]) & set(g[np.r_[tr, va]])) and not (set(g[va]) & set(g[tr]))
    torch.manual_seed(1000 * seed + f); m = AutoModelForSequenceClassification.from_pretrained(name, num_labels=4).to(D); m.config.use_cache = False
    n = EP * (len(tr) // 16 + 1); opt = torch.optim.AdamW(m.parameters(), 2e-5, weight_decay=.01, fused=True); sc = get_linear_schedule_with_warmup(opt, n // 10, n); best = (-1, None, 0)
    for ep in range(EP):
        m.train(); pm = torch.randperm(len(tr)).numpy()
        for i in range(0, len(tr), 16):
            b = torch.tensor(tr[pm[i:i+16]], device=D)
            with torch.autocast("cuda", dtype=torch.bfloat16): loss = F.cross_entropy(m(input_ids=I[b], attention_mask=A[b]).logits.float(), Y[b])
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step(); sc.step()
        s = f1_score(y[va], prob(m, va).argmax(1), average="macro")
        if s > best[0]: best = (s, prob(m, te), ep + 1)          # test probabilities of the epoch chosen on validation data
    st["P"][te] = best[1]; st["done"][f] = True; st["best"][f] = best[2]; np.savez(part, **st); print(tag, proto, seed, "fold", f, "val", round(best[0], 3), "test", round(f1_score(y[te], best[1].argmax(1), average="macro"), 3), "best epoch", best[2], round(time.time() - t0), "s", flush=True); del m, opt; torch.cuda.empty_cache()
if st["done"].all(): np.save(f"results/oof/{proto}_{seed}_{tag}.npy", st["P"]); os.remove(part); print("macro-F1", f1_score(y, st["P"].argmax(1), average="macro"))
