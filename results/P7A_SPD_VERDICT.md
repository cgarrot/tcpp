# P7-A — Courbe profondeur→précision + simulateur SPD : VERDICT KILL (2026-08-27)

## P7-A.1 — La courbe mesurée (probe zéro-entraînement, vrai lm_head BF16)

Sur données fraîches autoportantes (h aux couches [1,10,18,27,35,44,52,61] du
VRAI forward TCPP + argmax de la même passe) :

```
depth:     1     10    18    27    35    44    52     61
FR top-1:  0.4%  0.4%  4.5%  4.3%  6.1%  4.9%  9.2%  57.9%
FR top-4:  8.6%  8.4%  8.2%  7.6%  8.0%  7.9% 16.8%  81.1%
FR top-8:  9.5%  9.6%  9.2%  9.3%  8.6%  9.0% 21.9%  89.3%
RU top-1:  2.5%  1.8%  2.7%  3.2%  4.1%  6.6%  3.2%  53.3%
```

**Le signal argmax se cristallise presque entièrement dans les 3 dernières
couches** (9% → 58% entre les couches 52 et 61). Les couches 1-52 contiennent
≤9% d'information argmax à travers le lm_head. (Deux bugs corrigés en route :
norme Qwen `(1+w)` pas `w` ; fusion topk par chunks désalignée — la version
initiale donnait des 0% factices.)

## P7-A.2 — Simulateur (physique mesurée : 44GB @ 1.60GiB/s = 27.5s/sweep,
0.037ms/node-couche, courbe P7-A.1 en entrée)

```
stratégie                                commits/sweep   tok/s réel
─────────────────────────────────────────────────────────────────
A  chaîne EAGLE-3 RU (p=.52)                ~4            0.145
A  chaîne DFlash RU (p=.58)                 ~2            0.073
B  SPD staggered S=4/8/16/64 (honnête)      0.0           0.000  ← CASCADE
B2 SPD S=64 SANS cascade (borne sup irréel)  ~87           2.902
C  tree d=61, B=8 (containment 89%)         ~2-9          ≤0.3
─────────────────────────────────────────────────────────────────
I/O idéal (poids résidents, compute seul):  422 tok/s
40 tok/s réels exigent ≥1100 commits/sweep → per-token ≥99.9%
```

## Verdict

1. **SPD est tué par la courbe mesurée elle-même** : la prémisse du
   re-draft aux profondeurs intermédiaires (waves admises aux stages précoces)
   exige du signal dans les couches moyennes — il n'y en a PAS (≤9% avant la
   couche 52). La première wave meurt instantanément → cascade → 0 commit.
   Pire que la baseline.
2. **La contrainte de préfixe vérifié séquentiel lie toutes les variantes** :
   les commits/sweep = préfixe correct du flux provisionnel ≈ 1/(1−p), p ≤ 0.9
   partout (meilleur containment mesuré @B=8 : 89%). Les waves décalées ne
   multiplient pas les commits — elles portent le même préfixe.
3. **Même la borne sup irréaliste (2.9 tok/s) est 14× sous la cible.**
4. Selon le kill criterion (idéal <10 tok/s) : l'idéal passe (422) — mais le
   RÉEL est plafonné à ~0.1-0.3 tok/s par le substrate.

## La conclusion structurelle finale (le vrai résultat du programme)

```
44GB de poids doivent atteindre le GPU par fenêtre de tokens commités
SSD 1.6GiB/s → plancher 27.5s/sweep
commits/sweep ≤ ~10 (toutes méthodes mesurées, y compris SOTA externe)
→ plafond ~0.3-0.5 tok/s exact single-stream SUR CE SUBSTRATE.
Ce n'est PAS un théorème d'impossibilité : c'est le résultat expérimental que
toutes les familles réalistes testées (drafters locaux, EAGLE-3, DFlash,
progressive trees/rankers, SPD, trees top-k) partagent la même limite
structurelle. Un saut conceptuel majeur serait nécessaire pour la contourner.
```

**Le problème 40 tok/s est un problème de hiérarchie mémoire, pas
d'algorithme.** La même GPU, poids résidents (compute seul), fait **422 tok/s
exacts** — le GPU n'a jamais été le mur. Sur ce laptop :
- VRAM 8GB < 52GB → streaming obligatoire → mur interconnect
- Les 40 tok/s exacts exigent un substrate à poids résidents : ≥64GB VRAM,
  model-parallel multi-GPU, ou quantifié-résident (mais alors plus exact BF16)
- FreeToken 35B MoE (46-54 tok/s) l'atteint parce que ses experts chauds
  tiennent en VRAM — un autre régime, pas une autre algorithmique

P8 (certified-sparse) resterait utile comme attaque du sweep (27.5s → ~10s si
70% skip certifié) mais plafonnerait à ~0.5-1 tok/s avec commits ≤ 10 —
intéressant pour la science, pas pour 40.

## Artefacts

- `P7A1_DEPTH_CURVE.json` (courbe mesurée FR+RU)
- `/tmp/p7a1_probe.py` (probe), `/tmp/p7a2_sim.py` (simulateur)
- Données : `~/cs-train/dflash_aux.pt` (8 profondeurs + argmax, FR+RU)
