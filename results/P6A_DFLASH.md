# P6-A — DFlash (modal-labs/Qwen3.5-27B-DFlash) : évaluation offline (2026-08-27)

## Setup

- Drafter : modal-labs/Qwen3.5-27B-DFlash (2B params BF16, joint retrain Z-Lab+Modal,
  40k seq len, block diffusion) — entraîné pour Qwen/Qwen3.5-27B
- Config : 6 couches (5 sliding-window 4096 + 1 full), hidden 5120, GQA 32/8,
  head_dim 128, inter 17408, rope_theta 1e7, **block_size 16**, mask_token 248077
- Features : **fc[5120, 40960] sur les couches target [1,10,18,27,35,44,52,61]**
  + hidden_norm ; embed + lm_head empruntés au TARGET (notre BF16 exact TCPP)
- Sémantique SGLang répliquée : KV de contexte matérialisé depuis
  `hidden_norm(fc(concat 8 hiddens))` (k_norm + rope par position) ; bloc
  `[bonus, mask×15]` en une passe (attention non-causale intra-bloc) ;
  `hidden[1:] → lm_head → 15 tokens` ; accept = préfixe vs argmax greedy
  (même passe TCPP = vérité autoportante, mêmes textes que P5 → comparaison
  directe avec EAGLE-3)

## Résultats (mêmes blocs FR/RU que l'éval EAGLE-3)

```
                        DFLASH block16     EAGLE-3 (chaîne)    card DFlash (B200)
step-1 FR               39.3% (314/800)      12.8%              —
mean accept FR          0.65  (+1: 1.65)     ~1.05 (2.05)       —
step-1 RU               58.1% (50/86)        51.7%              —
mean accept RU          1.04  (+1: 2.04)     1.86  (2.86)       5.6-8.9
dist RU (0..6)          36/28/12/6/2/1/1
```

## Lecture

1. **DFlash bat EAGLE-3 en step-1** (FR : 39% vs 12.8% ; RU : 58% vs 52%) —
   le block diffusion transfère mieux cross-langue sur le premier token.
2. **Mais il dégrade plus vite en profondeur** : mean accept RU 2.04 vs 2.86.
   Le bloc est proposé en UNE passe sans raffinement autorégressif — les
   positions lointaines du bloc se trompent (dist FR : 61% des blocs à 0 accepté,
   mais 39% à ≥1). C'est précisément la faiblesse que DSpark/DeLS-Spec corrigent
   (dépendance séquentielle légère + head de confiance).
3. **Les deux restent 3-4× sous les chiffres de la card** (5.6-8.9 mesurés sur
   target FP8-matched, texte généré, anglais/code). Causes additionnelles chez
   nous : checkpoint 3.8-BF16 vs 3.5-FP8 (hiddens), langue/domaine, et
   **censure par greedy-consistance du corpus** (FR 61.5%, RU 81% — impossible
   de mesurer au-delà de la divergence corpus/greedy ; les nombres sont des
   bornes basses).

## Verdict (grille utilisateur : <10 commits = inutile pour 40 tok/s)

```
DFLASH RU: 2.04 | EAGLE-3 RU: 2.86   → les deux dans la bande "<10"
```

Exactement le scénario anticipé : **même un drafter DFlash public pour cette
famille 27B reste à ~2-3 tokens sur notre setup** → le speculative decoding
classique ne nous rapprochera pas des 40 tok/s. L'effort doit passer aux
méthodes qui changent la structure du problème :

- **P7 TCPP-SPD** : speculative PIPELINE decoding adapté single-GPU out-of-core
  (stages de couches, tokens en vol à différentes profondeurs) — la piste
  "ordre de grandeur"
- **MOONSHOT certified-sparse TCPP** : skip de blocs FFN avec bornes exactes
  + fallback — attaque directement les 44GB/pass
- P6-B (DSpark-style local head sur DFlash) : optionnel, gain attendu <2× sur
  mean accept (2.0 → ~3-4), insuffisant pour l'objectif mais utile au papier
- K16384 + Bole : seulement si un tree profond devient disponible

## Artefacts

- Collecte 8 couches : `~/cs-train/dflash_aux.pt` (FR 3 blocs + RU)
- `/tmp/p6a_collect.py`, `/tmp/p6a_eval.py` (forward SGLang répliqué)
- Drafter : `~/cs-train/dflash/` (4GB)
- Bug corrigé en route : `fr.sin` sans parenthèses (bound method) —
  l'erreur classique de ce genre d'implémentation manuelle
