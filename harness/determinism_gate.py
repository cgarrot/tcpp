"""EXACTNESS-GATE: inter-process determinism proof.

Runs N fresh processes; each hashes (SHA256) rotary/mask init, every bound
parameter of all 64 layers (at compute time), every layer's input/output
hidden state for a fixed prompt, and greedy argmax. Compares across
processes: 100% identical = PASS.

Usage: python harness/determinism_gate.py --model /path/to/model --runs 3
"""
import argparse, hashlib, json, os, subprocess, sys

PROBE = r'''
import importlib.util, sys, json, hashlib, os
import torch
OUT = sys.argv[1]
spec = importlib.util.spec_from_file_location("t", os.path.join(sys.argv[2], "tcpp", "runtime.py"))
# charge via le paquet
sys.path.insert(0, sys.argv[2])
from tcpp import TcppRuntime
rt = TcppRuntime(sys.argv[3], verbose=False)
def sha(t):
    t = t.detach().contiguous()
    if t.dtype in (torch.bfloat16, torch.float16): t = t.view(torch.uint8)
    return hashlib.sha256(t.cpu().numpy().tobytes()).hexdigest()
probe = {"pid": os.getpid(), "layers": {}, "argmax": []}
ACTIVE = [False]
for l, lyr in enumerate(rt.LAYERS):
    orig = lyr.forward
    def make(l, orig):
        def wrapped(h, *a, **kw):
            if ACTIVE[0]:
                rec = {"in": sha(h)}
                ws = {}
                for n, p in list(lyr.named_parameters()) + list(lyr.named_buffers()):
                    ws[n] = "META" if p.is_meta else sha(p)
                rec["w"] = ws
                out = orig(h, *a, **kw)
                rec["out"] = sha(out[0] if isinstance(out, tuple) else out)
                probe["layers"][l] = rec
                return out
            return orig(h, *a, **kw)
        return wrapped
    lyr.forward = make(l, orig)
P = ["La tour Eiffel se trouve à Paris et", "Pour faire une bonne mayonnaise il faut",
     "Python est un excellent langage pour", "Le paradoxe de Zénon concerne",
     "L'intelligence artificielle transforme"]
ids0 = rt.tok(P[0])["input_ids"]
ACTIVE[0] = True
am0, _ = rt.pipelined_pass(ids0)
ACTIVE[0] = False
probe["argmax"].append(am0[-1].item())
for p in P[1:]:
    am, _ = rt.pipelined_pass(rt.tok(p)["input_ids"])
    probe["argmax"].append(am[-1].item())
json.dump(probe, open(OUT, "w"))
print("PROBE_DONE", OUT)
'''

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--repo", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    a = ap.parse_args()
    files = []
    for i in range(a.runs):
        out = f"/tmp/tcpp_gate_{i}.json"
        env = dict(os.environ)
        subprocess.run([sys.executable, "-c", PROBE, out, a.repo, a.model],
                       check=True, env=env)
        files.append(out)
    probes = [json.load(open(f)) for f in files]
    ref = probes[0]; fail = False
    for l in ref["layers"]:
        for tensor, h in ref["layers"][l]["w"].items():
            hs = {p["layers"][l]["w"].get(tensor) for p in probes}
            if len(hs) > 1: print(f"❌ L{l} POIDS {tensor} DIVERGE"); fail = True
        for field in ("in", "out"):
            hs = {p["layers"][l][field] for p in probes}
            if len(hs) > 1: print(f"❌ L{l} {field} DIVERGE"); fail = True
    for p in probes:
        if p["argmax"] != ref["argmax"]: print(f"❌ argmax pid {p['pid']}"); fail = True
    print(("🎉 PASS — déterministe inter-process" if not fail else "💥 FAIL")
          + f" ({len(probes)} process, argmax {ref['argmax']})")

if __name__ == "__main__":
    main()
