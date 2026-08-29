# EXACTNESS-GATE PASS + K8192 EXACT — le verifier officiel monte à 172 pos/s (2026-08-27)

## 1. EXACTNESS-GATE : PASS total

3 processes frais (aucun patch, allocateur par défaut), comparaison byte-for-byte :

```
✅ INIT cos / sin / causal (rotary + masque)     : hash-identiques
✅ 64 couches × tous les tensors reconstruits    : SHA256 identiques (Niveau 1)
✅ 64 couches × input + output hidden states     : SHA256 identiques (Niveau 3)
✅ 5 argmax greedy                               : [1725, 535, 1147, 1147, 1147] × 3 process
```

**Le runtime TCPP est bit-exact déterministe inter-process.**
Aucune divergence de poids ni d'activations n'a été observée entre processes
sur ce protocole (3 processes, environnement identique) — formulation
rigoureuse : aucun race/buffer bug n'a été observé sur ce chemin validé.

Méthode : wrapper sur chaque `LAYERS[l].forward` qui hashe (SHA256) les
paramètres bindés (buffers GPU cycliques) au moment du compute + input/output.
Les tensors restés sur meta device sont marqués "META" (jamais lus par le
forward — états GDN initialisés paresseusement).

## 2. Causes racines des fausses alarmes précédentes

### 2a. Les "divergences SDPA" (4/10) n'étaient PAS du non-déterminisme
Mes wrappers v1 avaient DEUX bugs numériques graves :
1. **softmax en BF16** au lieu de `softmax(dtype=float32).to(bf16)` (l'eager HF
   fait le softmax en fp32 puis cast)
2. **transpose(1,2) manquant** → les têtes d'attention étaient BROUILLÉES
   (l'eager retourne [B,T,H,D], mes wrappers retournaient [B,H,T,D])

Les 6 prompts "divergents" étaient des quasi-égalités de logits que N'IMPORTE
quelle perturbation numérique basculait. → Tous les tests SDPA/chunked v1
sont invalides (mais le patch lui-même ÉTAIT effectif : `attention_interface`
est une variable locale résolue via les globals au moment de l'appel).

### 2b. Le forward manuel Phase 4 (argmax=0, top1=0.6%) : race condition
Ma réimplémentation de la boucle h2d omettait la garde de course du
`pipelined_pass` :

```python
if i >= RING_N:
    comp_done[i - RING_N].acquire()          # ← MANQUANT dans mes forwards manuels
    copy_stream.wait_event(comp_evs[i - RING_N])  # ← MANQUANT
```

Sans elle, la copie H2D de la couche i écrase le buffer pendant que la
couche i-2 compute encore → poids corrompus → sorties poubelles.
**Ceci invalide définitivement l'explication "contamination par fake-quant"
et le verdict "aucun signal" de Phase 4 : le harness lui-même était cassé.**

## 3. EXACT-ATTN v2 : query-chunked BIT-EXACT vs eager

Wrapper répliquant EXACTEMENT `eager_attention_forward` (softmax fp32→cast,
transpose, dropout, ordre des ops), découpant UNIQUEMENT les queries
(chaque chunk voit TOUTES les clés — jamais de découpe sur l'axe des clés).

Test A/B **dans le même process** (toggle du patch → zéro différence
d'environnement), critère : argmax + **hash SHA256 de la sortie de L63**
(couvre tout le hidden state après 64 couches — 1 bit de différence = hash diff) :

```
QCHUNK=512  : ARGMAX ✅ 10/10 | L63 HASHES ✅ bit-exact   (K2048: 4 chunks, K4096: 8 chunks)
QCHUNK=1024 : ARGMAX ✅ 10/10 | L63 HASHES ✅ bit-exact   (K2048: 2 chunks, K4096: 4 chunks)
QCHUNK=2048 : ARGMAX ✅ 10/10 | L63 HASHES ✅ bit-exact   (K4096: 2 chunks)
```

Le multi-chunk (GEMM M=chunk au lieu de M=T) ne change PAS les résultats
bit à bit pour trois shapes différentes : les kernels cuBLAS accumulent
identiquement par ligne de query. L'indépendance au kernel selection est
établie sur M∈{512,1024,2048} × T∈{2048,4096}.

## 4. K-BENCH : le verifier EXACT officiel

| K | wall | pos/s | VRAM | 40 tok/s exige |
|---|---|---|---|---|
| 2048 | 33.0s | 62.0 | 2.71GB | 1320 commits = 64.5% (1.6 nodes/tok) |
| 4096 | 37.5s | 109.3 | 2.83GB | 1499 commits = 36.6% (2.7 nodes/tok) |
| **8192** | **47.5s** | **172.4** | **4.08GB** | **1900 commits = 23.2% (4.3 nodes/tok)** |
| 16384 | OOM | — | — | activations MLP ~3GB ; masque fp32 complet = 1 GiB + transients (essai bf16-direct validé bit-exact, ne suffit plus) |

**K=8192 utilise le même query-chunked eager code path démontré bit-exact
contre eager aux tailles où une référence eager tient en mémoire**
(K2048/K4096 : argmax + hash L63 identiques).
À K8192 lui-même, la comparaison directe contre eager est impossible sur
cette machine (OOM) — l'équivalence est héritée par construction, pas
prouvée directement.
L'ancien benchmark "SDPA 171.6 pos/s" était valide en débit, invalide en
exactitude ; le nouveau est valide en débit et fondé sur le code path validé.

## 5. Budget 40 tok/s (K8192 exact)

```
40 tok/s × 47.5s = 1900 commits consécutifs requis
budget total = 8192 nodes
→ 4.3 nodes disponibles par token committé
→ le tree doit être quasi-chaîne + branches très bien placées
```

## 6. Prochaines étapes

1. ~~Sweep QCHUNK 512/2048~~ : ✅ FAIT — bit-exact sur 3 shapes
2. **K16384** : masque causal construit en bf16 par chunks (dans le wrapper)
   → élimine les 2.5GB du masque fp32 → K16384 ≈ 220+ pos/s attendus
3. **Phase 4 CORRIGÉE** : récolter les hidden states intermédiaires via
   wrappers sur le VRAI `pipelined_pass` (pas de forward manuel !) →
   rankers path-preserving → Progressive Tree à budget 8192

## Fichiers

- `/tmp/det_probe.py`, `/tmp/det_compare.py` : EXACTNESS-GATE
- `/tmp/exact_attn2.py` : A/B bit-exact même process
- `/tmp/k_bench_bitexact.py` : benchmark K8192 exact
- Probes JSON : `/tmp/det_p{1,2,3}.json`
