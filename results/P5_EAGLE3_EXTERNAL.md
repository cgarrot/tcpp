# P5 — EAGLE-3 EXTERNE (VirVen/Qwen3.5-27B-EAGLE3-v2) : ÉVALUATION OFFLINE (2026-08-27)

## Setup

- Drafter : VirVen/Qwen3.5-27B-EAGLE3-v2 (5.85GB BF16, 1 couche Llama,
  hidden 5120, 32/8 heads, fc[5120,15360] fusionnant les aux layers
  **[1, 31, 60]** (ids de la config — PAS l'offset +1 du patch SGLang, validé
  empiriquement), lm_head pleine 248320)
- Entraîné contre Qwen3.5-27B-FP8 sur ~50k exemples **Saiga (russe)**
- Forward implémenté selon la sémantique EXACTE de sglang/llama_eagle3.py :
  `fused=fc(cat aux)` ; `x=cat(input_ln(embed), hidden_norm(fused))` ;
  GQA+RoPE ; `h2=attn+fused` ; `h3=mlp(post_ln(h2))+h2` ;
  `logits=lm_head(rms(h3))` ; état porté = h3 pré-norme
- Hiddens : collecte golden harness sur NOTRE Qwen3.8-27B BF16 via TCPP
  (pipelined_pass, wrappers layers 1/2/31/32/60/61 + argmax de la même passe
  = vérité autoportante, zéro dépendance au vieux dataset)

## Résultats

### Step-1 acceptance (draft_argmax == target greedy argmax)

```
                    FRANÇAIS (val 5249 pos)   RUSSE (439 pos)
aux [1,31,60]             12.8%                  51.7%  ← config = bon set
aux [2,32,61]             10.4%                  (OOM, non mesuré)
baseline copy             —                      0.5%
random                    0.0004%                0.0004%
```

### Chaînes multi-step (greedy-consistantes, KV incrémental)

```
RUSSE : greedy-consistance 81.1% | 186 chaînes
  dist longueurs: 1×84, 2×59, 3×30, 4×11, 5×2
  mean accept len = 1.86 (+1 conv. EAGLE = 2.86)
FRANÇAIS: mean accept len = 1.05 (chaînes quasi toutes cassées à 1)
```

**Mean acceptance length 2.86 en langue d'entraînement** — c'est un vrai
drafter EAGLE-class fonctionnel (la model card : ">2.0 = utile"). Le shift
3.5-FP8 → 3.8-BF16 des hiddens NE TUE PAS le drafter ; le facteur dominant
est la LANGUE (12.8% → 51.7%).

### Le v5 local s'effondre sur données fraîches : 6.3%

```
v5 rechargé (poids ✓, protocole teacher-forced identique à l'entraînement):
  vieux dataset: 58.8% top-1   ← ARTÉFACT
  données fraîches alignées:    6.3% top-1   ← réalité
```

**Le vieux dataset drafter_data_v2 avait un désalignement interne**
(old target_topk[t][0] == fresh argmax[t] : 0.2% ; old greedy==corpus : 0%
vs fresh 61.5%). TOUTE la série v1-v9 ET les rankers Phase4-A (entraînés et
évalués sur ce dataset) sont **quarantainés** : leurs chiffres absolus sont
invalides. EAGLE-3 zero-shot cross-langue (12.8%) bat notre meilleur drafter
local (6.3%) d'un facteur 2 malgré le handicap de langue.

## Kill criteria (grille utilisateur)

```
<10 commits/pass    → EAGLE-3 actuel: FR 1.05, RU 2.86  ← "inutile pour 40 tok/s"
```

Et surtout, la math de throughput referme le débat quel que soit le drafter :

```
pass TCPP K8192 = 47.5s (plancher SSD ~30s quel que soit K)
40 tok/s ⇒ 1900 commits/pass ⇒ drafter parfait sur 1900 tokens consécutifs
meilleur EAGLE-3 réel : ~3 tokens/pass → 0.06 tok/s
écart : 600× — le mur est le WALL du verifier, pas la qualité du drafter
```

## Verdict 40 tok/s (single-stream, exact BF16, ce hardware)

**40 tok/s n'est pas réaliste avec le speculative decoding conventionnel et
les acceptance lengths qu'on sait actuellement obtenir.**

Nuance importante : la wall du verifier seule ne rend PAS 40 impossible —
un drafter parfait proposant exactement 1900 tokens donnerait 40 tok/s
(1900/47.5). La combinaison qui nous tue est :

```
wall pass : ~30–47 s minimum (streaming 44GB)
× acceptance réelle mesurée : ~1–3 tokens (EAGLE-3 RU 2.86, SOTA mondiale ~5–8)
```
Il faudrait transformer le second terme en 1200–1900 tokens, soit ~600×.
Tout drafter « simplement meilleur » (fine-tune FR : 12.8% → 50-60% attendu)
plafonne à ~0.1–0.2 tok/s exact. Les 40 tok/s restent atteignables
uniquement en changeant le problème : méthode produisant des centaines de
décisions séquentielles exactes par lecture unique des 44GB (inexistante
aujourd'hui), modèle différent (FreeToken 35B : 46-54 tok/s, démontré),
batch multi-séquences, ou acceptation d'une latence élevée par token.

## Ce que P5 a apporté de durable

1. **Méthodologie golden** : collecte (h, argmax) autoportante en une passe —
   le standard pour toute mesure future (le bug d'alignement du vieux dataset
   invalidait silencieusement v1-v9 + Phase4-A)
2. **Premier drafter fonctionnel du projet** : EAGLE-3 russe à 51.7% step-1
   sur nos hiddens BF16 — et le câblage exact documenté (aux [1,31,60],
   forward SGLang)
3. **Path fine-tuning identifié** : ré-entraîner fc+midlayer (~150M params,
   embed/lm_head gelés) sur données françaises fraîches — vraisemblablement
   40-60% step-1 FR atteignable → mean accept ~2-3 → ~0.1 tok/s exact

## Fichiers

- `/tmp/p5b_collect.py` → `~/cs-train/eagle3_aux_val.pt` (hids 1/2/31/32/60/61 + argmax)
- `/tmp/p5c_eagle_eval.py` (éval multi-step), `/tmp/p5d_russian.py` (russe)
- `/tmp/p5e_chains.py`, `/tmp/p5e_v5fresh.py` (chaînes RU + v5 fresh)
- Drafter : `~/cs-train/eagle3_27b/` (5.85GB)
