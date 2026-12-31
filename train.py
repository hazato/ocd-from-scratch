# train.py - Muon cho ma tran an, AdamW cho phan con lai, warmup + cosine, CTC
import time, json, math, sys
import numpy as np, torch, torch.nn as nn
from data import make_set, C2I, I2C, V
from model import TransformerCTC

torch.manual_seed(0); torch.set_num_threads(1)

# GPU DEVICE
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Training device:", DEVICE, flush=True)
if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0), flush=True)

STEPS = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
BS = 32
import os
BUDGET = 265
t0 = time.time()

def to_u8(imgs, words):
    """make_set tra ve tensor (N,1,32,128) 0..1 -> mang numpy uint8 (N,32,128) ma to_t can."""
    return imgs[:, 0].mul(255).round().byte().cpu().numpy(), words

if os.path.exists('cache.npz'):
    z = np.load('cache.npz', allow_pickle=True); Xtr, Wtr, Xva, Wva = z['a'], list(z['b']), z['c'], list(z['d'])
else:
    Xtr, Wtr = to_u8(*make_set(6000, 1)); Xva, Wva = to_u8(*make_set(600, 2))
    np.savez('cache.npz', a=Xtr, b=np.array(Wtr), c=Xva, d=np.array(Wva))

print("data", Xtr.shape, f"{time.time()-t0:.0f}s", flush=True)

def to_t(x):
    return (torch.from_numpy(x).float().div(255).sub(0.5).div(0.5)).unsqueeze(1).to(DEVICE)

def encode(words):
    tgt = torch.tensor([C2I[c] for w in words for c in w], device=DEVICE)
    return tgt, torch.tensor([len(w) for w in words], device=DEVICE)

def greedy(lp):                                    # lp: (T,B,V) -> list[str] (co gop lap + bo blank)
    idx = lp.argmax(2).T.tolist(); out = []
    for s in idx:
        r, prev = [], 0
        for k in s:
            if k != prev and k != 0: r.append(I2C[k])
            prev = k
        out.append("".join(r))
    return out

def cer(a, b):
    import difflib
    return 1 - difflib.SequenceMatcher(None, a, b).ratio() if (a or b) else 0

model = TransformerCTC(V).to(DEVICE)

mats = [p for n, p in model.blocks.named_parameters() if p.ndim == 2 and "norm" not in n]
ids = {id(p) for p in mats}
rest = [p for p in model.parameters() if id(p) not in ids]

opt_m = torch.optim.Muon(mats, lr=2e-3, weight_decay=0.01, adjust_lr_fn="match_rms_adamw")
opt_a = torch.optim.AdamW(rest, lr=2e-3, weight_decay=0.01)

print("Muon params", sum(p.numel() for p in mats), "| AdamW params", sum(p.numel() for p in rest), flush=True)

ctc = nn.CTCLoss(blank=0, zero_infinity=True)

def lr_at(s):
    return min(1, (s + 1) / 100) * 0.5 * (1 + math.cos(math.pi * s / STEPS))

def evaluate():
    model.eval(); preds = []
    with torch.no_grad():
        for i in range(0, len(Xva), 200):
            preds += greedy(model(to_t(Xva[i:i+200])))
    model.train()
    acc = np.mean([p == w for p, w in zip(preds, Wva)])
    return acc, np.mean([cer(p, w) for p, w in zip(preds, Wva)]), preds[:5]

log, start = [], 0

if os.path.exists('ckpt.pt'):
    ck = torch.load('ckpt.pt', map_location=DEVICE, weights_only=False)
    model.load_state_dict(ck['m'])
    opt_m.load_state_dict(ck['om'])
    opt_a.load_state_dict(ck['oa'])
    log, start = ck['log'], ck['step']
    print('resume at', start, flush=True)

if start >= STEPS:
    sys.exit('done')

for step in range(start, STEPS):
    rng = np.random.RandomState(step)

    for o in (opt_m, opt_a):
        for g in o.param_groups:
            g["lr"] = 2e-3 * lr_at(step)

    b = rng.randint(0, len(Xtr), BS)

    x = to_t(Xtr[b])
    x = x * (1 + 0.2 * (torch.rand(BS, 1, 1, 1, device=DEVICE) - 0.5))

    tgt, tl = encode([Wtr[i] for i in b])

    lp = model(x)

    loss = ctc(
        lp,
        tgt,
        torch.full((BS,), lp.size(0), dtype=torch.long, device=DEVICE),
        tl
    )

    opt_m.zero_grad(); opt_a.zero_grad()
    loss.backward()

    nn.utils.clip_grad_norm_(model.parameters(), 1.0)

    opt_m.step(); opt_a.step()

    if time.time() - t0 > BUDGET or step + 1 == STEPS:
        acc, c, sm = evaluate()
        log.append(dict(step=step + 1, loss=loss.item(), word_acc=acc, cer=c))

        print(f"step {step+1} loss {loss.item():.3f} word_acc {acc:.3f} CER {c:.3f} {time.time()-t0:.0f}s", flush=True)

        torch.save(dict(m=model.state_dict(), om=opt_m.state_dict(), oa=opt_a.state_dict(), log=log, step=step + 1), 'ckpt.pt')

        if step + 1 < STEPS:
            sys.exit('paused')
        break

    if (step + 1) % 100 == 0:
        acc, c, sm = evaluate()
        log.append(dict(step=step + 1, loss=loss.item(), word_acc=acc, cer=c))
        print(f"step {step+1} loss {loss.item():.3f} word_acc {acc:.3f} CER {c:.3f} {time.time()-t0:.0f}s", flush=True)

torch.save(model.state_dict(), "rec_best.pt")
json.dump(log, open("train_log.json", "w"))
print("samples", list(zip(sm, Wva[:5])))