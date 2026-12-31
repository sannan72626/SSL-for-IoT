"""usage: transformer.py HF_MODEL TAG protocol seed epochs [max_folds]   Fine-tuned code transformer on the same folds, validation split and selection rule as train.py.
Input: code without comments, whole contract as up to 8 windows of 512 subword tokens, window vectors joined by max and mean pooling. Writes results/oof/<protocol>_<seed>_<TAG>.npy (resumable per fold)."""
import sys, os, time, json, warnings; warnings.filterwarnings("ignore"); os.environ["TOKENIZERS_PARALLELISM"] = "false"; os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
import numpy as np, torch, torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import f1_score
from transformers import AutoTokenizer, AutoModel, get_linear_schedule_with_warmup, logging as hl; hl.set_verbosity_error()
from common import load_labeled, _C1, _C2
name, tag, proto, seed, EP = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]); mf = int(sys.argv[6]) if len(sys.argv) > 6 else 5; D = "cuda"
code, _ = load_labeled(); M = np.load("data/meta.npz"); y, g = M["y"], M["g8"]; dis = proto == "disjoint"; K = StratifiedGroupKFold if dis else StratifiedKFold; ix = np.arange(len(y))
tk = AutoTokenizer.from_pretrained(name); W = 8; Y = torch.tensor(y, device=D); WIN = []
for c in code:
    t = tk(" ".join(_C2.sub(" ", _C1.sub(" ", c)).split()), add_special_tokens=False, truncation=True, max_length=510 * W)["input_ids"]; w = [[tk.cls_token_id] + t[k:k+510] + [tk.sep_token_id] for k in range(0, max(1, len(t)), 510)]; WIN.append(w)
print("windows per contract, mean", np.mean([len(w) for w in WIN]), "share at the 8-window cap", np.mean([len(w) == W for w in WIN]), flush=True)
class Net(torch.nn.Module):
    def __init__(s): super().__init__(); s.b = AutoModel.from_pretrained(name, add_pooling_layer=False); s.dr = torch.nn.Dropout(.1); s.o = torch.nn.Linear(1536, 4)
    def forward(s, ids):
        w = [x for i in ids for x in WIN[i]]; own = torch.tensor([k for k, i in enumerate(ids) for _ in WIN[i]], device=D); n = max(map(len, w)); I = torch.full((len(w), n), tk.pad_token_id, device=D); A = torch.zeros((len(w), n), dtype=torch.long, device=D)
        for k, x in enumerate(w): I[k, :len(x)] = torch.tensor(x, device=D); A[k, :len(x)] = 1
        h = s.b(input_ids=I, attention_mask=A).last_hidden_state[:, 0].float(); q = [torch.cat([h[own == k].amax(0), h[own == k].mean(0)]) for k in range(len(ids))]; return s.o(s.dr(torch.stack(q)))
part = f"results/oof/part_{proto}_{seed}_{tag}.npz"; st = dict(np.load(part)) if os.path.exists(part) else dict(P=np.zeros((len(y), 4), np.float32), done=np.zeros(5, bool), best=np.zeros(5, int))
def prob(m, idx):
    m.eval(); o = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(idx), 4): o.append(m(idx[i:i+4]).float().softmax(1))
    return torch.cat(o).cpu().numpy()
t0 = time.time()
for f, (tr, te) in enumerate(K(5, shuffle=True, random_state=seed).split(ix, y, g)):
    if st["done"][f] or f >= mf: continue
    a, b = next(K(8, shuffle=True, random_state=seed + 100).split(tr, y[tr], g[tr])); va, tr = tr[b], tr[a]
    if dis: assert not (set(g[te]) & set(g[np.r_[tr, va]])) and not (set(g[va]) & set(g[tr]))
    torch.manual_seed(1000 * seed + f); m = Net().to(D)
    n = EP * (len(tr) // 16 + 1); opt = torch.optim.AdamW(m.parameters(), 2e-5, weight_decay=.01, fused=True); sc = get_linear_schedule_with_warmup(opt, n // 10, n); best = (-1, None, 0)
    for ep in range(EP):
        m.train(); pm = torch.randperm(len(tr)).numpy()
        for i in range(0, len(tr), 16):
            bt = tr[pm[i:i+16]]; opt.zero_grad()
            for k in range(0, len(bt), 2):                   # gradient accumulation, two contracts at a time
                b = bt[k:k+2]
                with torch.autocast("cuda", dtype=torch.bfloat16): lo = m(b)
                (F.cross_entropy(lo.float(), Y[b], reduction="sum") / len(bt)).backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step(); sc.step()
        s = f1_score(y[va], prob(m, va).argmax(1), average="macro")
        if s > best[0]: best = (s, prob(m, te), ep + 1)          # test probabilities of the epoch chosen on validation data
    st["P"][te] = best[1]; st["done"][f] = True; st["best"][f] = best[2]; np.savez(part, **st); print(tag, proto, seed, "fold", f, "val", round(best[0], 3), "test", round(f1_score(y[te], best[1].argmax(1), average="macro"), 3), "best epoch", best[2], round(time.time() - t0), "s", flush=True); del m, opt; torch.cuda.empty_cache()
if st["done"].all(): np.save(f"results/oof/{proto}_{seed}_{tag}.npy", st["P"]); os.remove(part); print("macro-F1", f1_score(y, st["P"].argmax(1), average="macro"))
