"""TCPP CLI — exact out-of-core inference for large dense LLMs.

Usage:
  python -m tcpp sanity   --model /path/to/Qwen3.8-27B
  python -m tcpp bench    --model /path/to/Qwen3.8-27B --k 2048 4096 8192
  python -m tcpp generate --model /path/to/Qwen3.8-27B \
      --prompt "La tour Eiffel se trouve à Paris et" --max-new 8
"""
import argparse


def main():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model", required=True, help="local HF snapshot dir (safetensors)")
    common.add_argument("--resident", type=int, default=None, help="layers kept in RAM (auto)")
    common.add_argument("--qchunk", type=int, default=1024, help="query chunk (exact attention)")
    common.add_argument("--no-drop-caches", action="store_true")

    ap = argparse.ArgumentParser(prog="tcpp", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("sanity", parents=[common])
    b = sub.add_parser("bench", parents=[common])
    b.add_argument("--k", type=int, nargs="+", default=[2048])
    g = sub.add_parser("generate", parents=[common])
    g.add_argument("--prompt", required=True)
    g.add_argument("--max-new", type=int, default=8)

    a = ap.parse_args()
    from .runtime import TcppRuntime
    rt = TcppRuntime(a.model, resident=a.resident, qchunk=a.qchunk,
                     drop_caches=not a.no_drop_caches)

    if a.cmd == "sanity":
        ids = rt.tok("La tour Eiffel se trouve à Paris et")["input_ids"]
        am, st = rt.pipelined_pass(ids)
        tok = rt.tok.decode(am[-1:].tolist())
        ok = am[-1].item() == 1725
        print(f"SANITY: argmax={am[-1].item()} {tok!r} {'OK' if ok else '(verifier la reference)'}")
        print(st)

    elif a.cmd == "bench":
        base = rt.tok("Histoire de France, ses rois et ses révolutions. ")["input_ids"]
        for K in a.k:
            ids = (base * (K // len(base) + 1))[:K]
            am, st = rt.pipelined_pass(ids)
            print(am and st, flush=True)

    elif a.cmd == "generate":
        ids = rt.tok(a.prompt)["input_ids"]
        print(f"[tcpp] prompt: {a.prompt!r} ({len(ids)} tokens)")
        print(f"[tcpp] greedy exact — ~1 sweep (~30s NVMe) par token", flush=True)
        import time
        t0 = time.time()
        out, _ = rt.generate(ids, max_new=a.max_new)
        text = rt.tok.decode(out)
        print(f"\n=== SORTIE ===\n{text}\n=== {a.max_new} tokens en {time.time()-t0:.0f}s ===")


if __name__ == "__main__":
    main()
