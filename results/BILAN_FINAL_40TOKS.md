# BILAN FINAL — 40 tok/s exacts BF16 sur un dense 27B hors-VRAM (2026-08-27)

## L'objectif et sa contrainte dure

Faire générer **40 tok/s EXACTS** (séquence greedy BF16 identique bit à bit) par
Qwen3.8-27B dense (52GB BF16, 64 couches hybrides GDN/attention) sur un laptop
RTX 3070 8GB + 32GB RAM + NVMe. Toute approximation autorisée pour prédire,
jamais comme autorité finale.

## Verdict final

**Objectif pratiquement mort sur ce substrate — pour une raison qui n'est ni
le GPU, ni TCPP, ni le drafter :**

```
44GB de poids doivent traverser SSD→RAM→GPU par fenêtre de tokens commités
  SSD 1.6 GiB/s           → plancher ~27.5 s / sweep complet
  commits/sweep mesurés   → ≤ ~10 pour TOUTE famille testée
                             (chaîne EAGLE-3 : 2.9 ; DFlash : 2.0 ;
                              tree top-8 @d61 : ~9 plafond théorique)
  ─────────────────────────────────────────────────────────────
  plafond réel ~0.3-0.5 tok/s exact single-stream

  Plafond compute-only ESTIMÉ/SIMULÉ (poids supposés résidents) : ~422 tok/s
  — ce n'est pas un benchmark réel d'un 27B résident sur cette 3070,
  c'est la borne haute de la GPU dérivée des temps de calcul mesurés
```

**Le mur est la hiérarchie mémoire, pas le compute ni les algorithmes.**
Nuance systématique : ce n'est PAS une impossibilité théorique — toutes les
familles réalistes testées convergent vers cette limite structurelle ; aucun
résultat ne montre qu'un futur algorithme ne pourrait pas la contourner.

## Ce qui a été construit (acquis durables)

1. **TCPP : exécution EXACTE d'un 27B BF16 avec 8GB de VRAM**
   - Pack 44.2GB (base Q8 + résidus k16 zstd) : reconstruction 27B/27B poids
     SHA256 bit-exacte
   - Runtime Python end-to-end exact : K2048 = 33s, **K8192 = 47.5s (172.4 pos/s)**
     avec query-chunked attention bit-exacte vs eager (démontrée aux tailles de
     référence ; équivalence par construction à K8192)
   - **Déterminisme inter-process prouvé** : 3 processes frais → tous hashes
     (poids, activations couche par couche, argmax) identiques
   - Pipeline C++ : PIPE7-B 20.2s/sweep (4 workers zstd, zéro sync bloquante)
2. **Méthodologie golden** : collecte (hidden states + argmax) autoportante en
   une passe — le standard qui a permis de découvrir le désalignement du
   premier dataset (v5 : 58.8% revus à 6.3% réels) et de quarantainer
   v1-v9 + les premiers rankers
3. **Évaluation propre de la SOTA externe des drafters** :
   - EAGLE-3 (VirVen, 1B, russe) : 51.7% step-1 RU / 12.8% FR, mean accept 2.86
   - DFlash (modal-labs, 2B block diffusion) : 58.1% step-1 RU (bat EAGLE-3 en
     step-1 FR : 39.3% vs 12.8%) mais dégrade plus vite : mean accept 2.04
   - Les deux 3-4× sous leurs chiffres de card (target FP8-matched + langue)
4. **La courbe profondeur→précision** (probe zéro-entraînement, vrai lm_head) :
   le signal argmax passe de ≤9% (couches 1-52) à 58% (couche 61) —
   **la décision se cristallise dans les 3 dernières couches**
5. **Le simulateur SPD** : la prémisse du pipeline spéculatif (re-draft aux
   stages intermédiaires) est réfutée par cette courbe (waves précoces = bruit
   → cascade → 0 commit) ; borne sup irréaliste : 2.9 tok/s (14× sous cible)

## L'histoire expérimentale — résultats DÉFINITIFS vs INVALIDÉS

### Résultats définitifs (données golden autoportantes, à conserver)

| Famille | Résultat | Pourquoi ça plafonne |
|---|---|---|
| EAGLE-3 externe (VirVen) | mean accept 2.86 (RU), 51.7% step-1 | acceptance × wall : 2.86/47.5s = 0.06 tok/s |
| DFlash externe (modal-labs) | mean accept 2.04 (RU), step-1 58% | dégradation rapide en profondeur du bloc |
| Courbe profondeur→précision | ≤9% (L1-52) → 58% (L61) | le signal naît dans les 3 dernières couches |
| SPD (simulateur) | 0 commit réaliste / 2.9 tok/s borne sup | préfixe vérifié séquentiel + cascade | 
| Sweep K (512→16384) | 172 pos/s exact @K8192 | amortit les poids sur K nodes, ne crée pas de commits |
| Runtime TCPP | bit-exact, déterministe inter-process | — (c'est un acquis, pas une limite) |

### Résultats INVALIDÉS (dataset désaligné — plus utilisables scientifiquement)

| Famille | Ancien chiffre | Statut |
|---|---|---|
| Drafters v1-v9 | « 58.8% top-1 » (v5) | INVALIDÉ — v5 re-mesuré : 6.3% sur données fraîches |
| Rankers path-preserving | « r@4 87.5% » | INVALIDÉ — entraînés ET évalués sur données désalignées |
| Phase 4 initiale | « aucun signal » | INVALIDÉ — harness corrompu (race + forward manuel cassé) |

(Le désalignement du dataset original est lui-même un acquis méthodologique :
la collecte autoportante h+argmax en une passe est le standard qui l'a démasqué.)

### Non testées / estimées

| Famille | Estimation | Statut |
|---|---|---|
| Certified-sparse (P8) | 0.5-1 tok/s | non implémentée ; attaque le sweep, pas les commits |

## Si l'on veut vraiment 40 tok/s : changer le substrate, garder TCPP

| Option | Ce que ça donne | Ce qui se transfère de ce projet |
|---|---|---|
| Classe ≥64GB de mémoire GPU rapide (ou unifiée) | plafond compute-only simulé ~422 tok/s exacts | le runtime exact, le verifier, tout |
| Multi-GPU fournissant assez de mémoire effective (avec marge KV/GDN/activations) | résident effectif, dizaines de tok/s | TCPP packaging + streaming, K-pass verifier |
| Quantification résidente (Q4/Q8 en VRAM) | rapide mais **abandonne le bit-exact BF16** | hors contrainte du projet |
| MoE/sparse (FreeToken 35B : 46-54 tok/s) | déjà démontré sur ce laptop | autre régime : experts chauds en VRAM |

La machine minimale pour 40 tok/s exacts : **assez de mémoire GPU rapide pour
que les ~52GB BF16 (+ overhead runtime : KV/GDN, activations, fragmentation)
restent résidents** — en pratique classe 64GB+, ou un multi-GPU avec mémoire
effective suffisante. (48GB bruts ne suffisent PAS : 52GB de poids + overhead.)
Le GPU actuel suffit largement en compute.

## Contributions scientifiques publiable

1. Runtime exact out-of-core bit-exact pour dense 27B BF16 sur 8GB VRAM
   (+ preuve de déterminisme inter-process complète)
2. Quantification propre de la limite : acceptance séquentielle × floor I/O —
   pourquoi le speculative decoding classique ne sauve pas l'out-of-core
3. Courbe profondeur→précision du argmax (le signal naît dans les 3 dernières
   couches) — mesure propre, méthodologie autoportante
4. Évaluation croisée EAGLE-3 / DFlash cross-checkpoint/cross-langue
5. Le point de bascule du papier : **~422 tok/s de plafond compute-only
   simulé (poids résidents) vs ~0.3 tok/s réels — le problème 40 tok/s est un
   problème de placement mémoire, pas d'algorithme** (constat empirique :
   toutes les familles testées convergent vers cette limite)

## Rapports clés (tous syncés Debian + Mac)

TCPP_A4_FINAL · EXACTNESS_GATE_PASS · P5_EAGLE3_EXTERNAL · P6A_DFLASH ·
P7A_SPD_VERDICT · PHASE4A_FINAL_VERDICT · K8192_SDPA_RESULT · GOAL_STATUS_PIPE7B
