"""Golden harness: collect (hidden states + argmax) from the SAME pass.

Self-contained targets — no dataset alignment ambiguity possible.
Usage: python harness/golden_collect.py --model DIR --layers 1 31 60 \
       --text-file corpus.txt --out golden.pt
"""
import argparse, os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tcpp import TcppRuntime

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--layers", type=int, nargs="+", default=[1, 31, 60])
    ap.add_argument("--text-file", required=True)
    ap.add_argument("--block", type=int, default=2048)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rt = TcppRuntime(a.model, verbose=False)
    CAP = {}
    for l in a.layers:
        lyr = rt.LAYERS[l]; orig = lyr.forward
        def make(l, orig):
            def wrapped(h, *ar, **kw):
                out = orig(h, *ar, **kw)
                CAP.setdefault(l, []).append(out[0] if isinstance(out, tuple) else out)
                return out
            return wrapped
        lyr.forward = make(l, orig)
    ids = rt.tok(open(a.text_file).read())["input_ids"]
    blocks = []
    for i in range(0, len(ids), a.block):
        chunk = ids[i:i + a.block]
        CAP.clear()
        am, st = rt.pipelined_pass(chunk)
        blocks.append({"ids": torch.tensor(chunk), "argmax": am.cpu(),
                       **{f"h{l}": CAP[l][0][0].float().cpu() for l in CAP}})
        print(f"bloc {len(blocks)}: {len(chunk)} tok {st['wall_s']}s", flush=True)
    torch.save({"blocks": blocks, "layers": a.layers}, a.out)
    n = sum(len(b["ids"]) - 1 for b in blocks)
    m = sum((b["ids"][1:] == b["argmax"][:len(b["ids"])-1]).sum().item() for b in blocks)
    print(f"golden: {n} pos | greedy==corpus {100*m/n:.1f}% → {a.out}")

if __name__ == "__main__":
    main()
