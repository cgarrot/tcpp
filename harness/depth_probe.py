"""Depth→argmax-accuracy curve (zero-training probe, target lm_head).

For each collected depth d: argmax(norm(h_d) @ lm_head) vs the target's
own argmax (from the same pass). Measures where the decision crystallizes.
Requires a golden collection (golden_collect.py).
"""
import argparse, os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tcpp import TcppRuntime

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--golden", required=True)
ap.add_argument("--topk", type=int, default=8)
a = ap.parse_args()
rt = TcppRuntime(a.model, verbose=False)
f2, off2, nb2, _, shp2 = rt.SPECIALS["lm_head.weight"]
LM = torch.frombuffer(memoryview(np.memmap(f2, dtype=np.uint8, mode="r")[off2:off2+nb2]),
                      dtype=torch.bfloat16).view(*shp2)
f3, off3, nb3, _, shp3 = rt.SPECIALS["norm.weight"]
NRM = torch.frombuffer(memoryview(np.memmap(f3, dtype=np.uint8, mode="r")[off3:off3+nb3]),
                       dtype=torch.bfloat16).view(*shp3).to("cuda").float()
data = torch.load(a.golden, map_location="cpu", weights_only=False)
DEV = "cuda"; K = a.topk
print(f"{'depth':>6} | top-1 | top-4 | top-8")
for d in data["layers"]:
    t1 = t4 = t8 = n = 0
    for b in data["blocks"]:
        ids, am = b["ids"], b["argmax"]; nn = len(ids) - 1
        tgt = am[:nn]
        h = b[f"h{d}"][:nn].to(DEV, torch.bfloat16).float()
        h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6) * (1.0 + NRM)  # Qwen (1+w)
        tv = torch.full((nn, K), -1e30, device=DEV); ti = torch.zeros(nn, K, dtype=torch.long, device=DEV)
        for j0 in range(0, LM.shape[0], 100000):
            Wg = LM[j0:j0+100000].to(DEV)
            lg = (h.to(torch.bfloat16) @ Wg.t()).float()
            v, i = lg.topk(K, -1); i = i + j0
            cv = torch.cat([tv, v], -1); ci = torch.cat([ti, i], -1)
            tv, sel = cv.topk(K, -1); ti = torch.gather(ci, 1, sel)
            del Wg, lg, v, i
        pred = ti.cpu()
        t1 += (pred[:, 0] == tgt).sum().item()
        t4 += (pred[:, :4] == tgt.unsqueeze(1)).any(1).sum().item()
        t8 += (pred == tgt.unsqueeze(1)).any(1).sum().item()
        n += nn
    print(f"{d:>6} | {100*t1/n:.1f}% | {100*t4/n:.1f}% | {100*t8/n:.1f}%")

if __name__ == "__main__":
    pass
