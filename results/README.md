# Lab reports & measured results

These are the original experiment reports from the research program, shipped
as-is for reproducibility. The `*.md` files reference `/tmp/p*.py` scripts
from the lab machine; their cleaned-up equivalents live in `../harness/`
(determinism gate, golden collector, depth probe). Key machine-readable
result: `P7A1_DEPTH_CURVE.json` (depth → argmax-accuracy, FR + RU).

| File | Content |
|---|---|
| `EXACTNESS_GATE_PASS.md` | 3-process determinism proof + bit-exact attention validation |
| `P5_EAGLE3_EXTERNAL.md` | EAGLE-3 (VirVen) offline evaluation on exact BF16 targets |
| `P6A_DFLASH.md` | DFlash (modal-labs) offline evaluation |
| `P7A_SPD_VERDICT.md` | depth-accuracy curve + speculative-pipeline simulation & verdict |
| `BILAN_FINAL_40TOKS.md` | final program synthesis (French) |
| `E2E_TEST.md` | end-to-end package test log (exact greedy generation) |
