# Axe 1 : HandMDM, BOBSL3DT et HandX

Ce document explique ce que l'on cherche à faire dans l'axe 1, les subtilités des deux datasets, l'architecture utilisée et le plan de travail.
Les points marqués **(à vérifier)** n'ont pas encore été confirmés dans le code ou les données.

---

## 1. La question en une phrase

Un modèle texte → mouvement de mains entraîné **uniquement sur de la langue des signes** (HandMDM sur BOBSL3DT) généralise-t-il à des **gestes du quotidien** (HandX) ?
Et l'**entraîner sur les deux datasets** l'améliore-t-il sur les deux ?

On garde toujours **le même modèle** (HandMDM) et on ne fait varier que **les données d'entraînement**. Ainsi, toute différence de résultat vient des données.

---

## 2. Les deux datasets

### 2.1 BOBSL3DT (sign language)

- **Origine :** BOBSL = vidéos d'émissions de la BBC avec un interprète en langue des signes britannique (accord BBC requis).
  BOBSL3DT = version 3D construite par le papier HandMDM.
- **Extraction 3D :** le corps vient de SMPLer-X et les mains de HaMeR. Une petite optimisation recolle les mains au corps au niveau du poignet.
- **Format du mouvement : SMPL-X, 274D par frame, rotations en 6D, 25 fps.**

  | Dimensions | Contenu |
  |---|---|
  | 0–78 | haut du corps : 13 joints × 6D (spine1, spine2, spine3, neck, collars, head, shoulders, elbows, **wrists**) |
  | 78–168 | main gauche : 15 joints des doigts × 6D |
  | 168–258 | main droite : 15 joints des doigts × 6D |
  | 258–264 | mâchoire |
  | 264–274 | expression du visage |

- **Ce qui n'est PAS dans les 274D :** le bassin, l'orientation globale du corps, la translation et la forme du signeur (betas).
  Pour reconstruire la position 3D des mains, HandMDM met des valeurs fixes (`global_orient` et `transl` codés en dur dans `prepare/motion_feats_to_smpl.py`).
- **Stockage :**
  - **LMDB `lmdb--bobsl3dt`** : une entrée **par frame** de chaque épisode BOBSL (clé `<episode>/<frame:07d>.np`, à partir de 1), valeurs en float16.
    Fourni sous le nom `lmdb--bobsl_w_mano_6d_v6-limit-1962` (126 Go, 132 M frames). Une première copie était tronquée : on vérifie qu'un LMDB est complet en comparant `(last_pgno + 1) × psize` à la taille du fichier.
  - **Annotations** (`datasets/annotations/<nom>/annotations.json` + `splits/*.txt`) : chaque exemple donne un épisode, un instant de début et de fin **en secondes**, et une ou plusieurs descriptions textuelles.
  - Le loader découpe le LMDB entre `start` et `end` pour reconstruire l'extrait.
  - **`motion_pickles`** (70 Go) : paramètres SMPL-X complets par épisode. **Inutiles pour tous les axes**, car HandMDM ne génère que les 274D. À garder seulement comme secours pour reconstruire le LMDB.
- **Piège :** le LMDB contient des poses pour **toutes** les frames de BOBSL, mais seules celles des extraits BOBSL3DT ont été nettoyées.
  Les autres peuvent contenir des poses inventées (frames sans personne) et des poignets non recollés.
  → **Toujours passer par les annotations**, jamais lire le LMDB au hasard.
- **Dossiers d'annotations :**
  - `bobsl3dt` : entraînement (train/val), plus les embeddings CLIP précalculés.
  - `bobsl3dt_test_manually_cleaned_phon` : test nettoyé à la main.
  - `bobsl3dt_test_manually_cleaned_phon_ms` : **celui du Table 2** (`eval.yaml`), split `test_unseen` (signes absents de l'entraînement).
- **Textes :** des descriptions générées à partir de la phonologie des signes (forme de la main, position, orientation, mouvement).
  **6 annotations par keyid** (7,1 M en train pour 1,18 M keyids) qui portent sur le même extrait : 6 textes pour un mouvement. HandMDM en tire un au hasard à chaque passage en train et prend le n° 0 en test.
  Elles nomment déjà la main concernée, par exemple : *« The right hand, shaped as a fist with the thumb extended upwards, is positioned so the thumb tip touches the chin. The palm faces sideways »*.
- **Durées :** les extraits sont courts. À l'entraînement, HandMDM garde ceux de 0 à 3 s (`max_seconds: 3.0`), et l'inférence d'exemple génère 15 frames (0,6 s).
- **Checkpoints officiels :** `mdm_bobsl3dt_phonology_hms` (celui du Table 2, utilisé partout) et `mdm_bobsl3dt_phonology` (autre variante de texte, gardé pour comparaison).
- **Statistiques de normalisation :** fournies dans le repo HandMDM (`motion_stats/bobsl3dt`, `text_stats/bobsl3dt/clip`) et aussi enregistrées dans le checkpoint.

- **Pas de fuite vers le test** (`data/check_bobsl_overlap.py`, 22/12) : aucun clip de `test_seen` ni de `test_unseen` ne vient d'un épisode du train (0 sur 35 et 0 sur 33 épisodes). La val (all − train, 131 562 clips) vient des mêmes épisodes que le train, sans extrait identique ; 276 clips (0,2 %) recouvrent un peu un clip du train, dont 42 à plus de 50 %. Négligeable, mais la val reste plus facile que le test (mêmes émissions) : elle sert à choisir, jamais à annoncer un score.

### 2.2 HandX (gestes bimanuels du quotidien)

- **Origine :** des mouvements agrégés de plusieurs datasets de capture.
  On utilise le **sous-ensemble redistribué, sans ARCTIC ni H2O** (licences).
- **Fichiers bruts :** `{split}_can_pos_all_wotextfeat.npz` (positions dans le repère canonique) et `{split}_mano.npz` (paramètres MANO), plus `handx_to_dataset_source_release.json` (dataset d'origine de chaque séquence).
- **Notre format (LMDB `handx_v2`, voir `data/handx_preprocessor.py`) : 198D par frame.**

  | Dimensions | Contenu |
  |---|---|
  | 0–3 | translation main gauche |
  | 3–99 | main gauche : 16 rotations × 6D (orientation globale du poignet + 15 doigts) |
  | 99–102 | translation main droite |
  | 102–198 | main droite : 16 rotations × 6D |

  On y trouve aussi les betas MANO par main `[T, 10]`, les positions des articulations `[T, 2, 21, 3]` (utilisées par l'évaluateur HandX) et un masque de frames.
- **Séquences de 60 frames = 2 s à 30 fps** (papier HandX, App. A.3).
- **Splits : train et test seulement**, sans validation. Il faudra en découper une dans le train si besoin.
- **Textes : trois champs par séquence**, main gauche / main droite / interaction, chacun avec plusieurs paraphrases.
  Notre préprocesseur les fusionne avec un gabarit :
  `"Left hand: … Right hand: … Interaction: …"`.
  Les embeddings stockés dans le LMDB sont ceux de **T5-small** (pour l'axe 2). **Pour HandMDM, il faudra calculer des embeddings CLIP.**
- **Statistiques :** calculées sur le train uniquement, stockées dans le LMDB.

### 2.3 Les différences qui comptent

| | BOBSL3DT | HandX | Conséquence |
|---|---|---|---|
| Représentation | corps SMPL-X 274D | 2 mains MANO 198D | conversion nécessaire (§3) |
| Position des mains | relative au corps, sans translation globale | translation de chaque main dans un repère canonique | position des poignets à reconstruire par cinématique directe |
| Fréquence | 25 fps | 30 fps | rééchantillonnage |
| Durée | ≤ 3 s, souvent < 1 s | 60 frames (2 s) | longueurs très différentes |
| Type de geste | signes, près du visage et du torse | manipulations, interactions entre les mains, grands déplacements | écart de domaine |
| Texte | phrase libre (phonologie) | 3 champs (gauche / droite / interaction) | choix du format (§4) |
| Évaluateur officiel | THMR (a besoin du corps) | évaluateur HandX (positions des articulations) | évaluateur commun à entraîner (§6) |

---

## 3. Représentation commune et conversion BOBSL3DT → 198D

Tous les modèles de l'expérience (c) travaillent en **198D (format HandX)**, car seules les mains nous intéressent.
La **même fonction** convertit la vérité terrain BOBSL3DT et les sorties du HandMDM officiel (nécessaire pour (b)), et sert à la visualisation.

**Ce qu'on sait (sources : `prepare/motion_feats_to_smpl.py` et `src/tools/vis.py` de HandMDM ; papier HandX App. A.2–A.3 ; `data/processing/ARCTIC/*.py` de HandX) :**

| | BOBSL3DT (SMPL-X) | HandX (MANO) |
|---|---|---|
| Rotations | 6D stockée **transposée** : HandMDM fait `-matrix_to("axisangle", …)`, et négatif d'un axis-angle = rotation inverse = transposée | 6D standard (2 premières lignes de la matrice) |
| Main au repos | `flat_hand_mean=True` (pose absolue) | **`flat_hand_mean=False`** (pose relative à la main moyenne MANO), mesuré |
| Ordre des 15 joints des doigts | index, majeur, auriculaire, annulaire, pouce | identique (SMPL-X reprend MANO) |
| Orientation du poignet | relative au coude (chaîne du corps) | globale, dans le repère canonique |
| Position | aucune (bassin, orientation globale et translation fixes dans HandMDM) | `transl` MANO : poignet = `transl` + joint racine de MANO au repos (dépend des betas) |
| Repère | caméra (fixé par HandMDM) | **mètres** ; z = haut, x ≈ gauche → droite, y ≈ vers les doigts, origine ≈ entre les poignets, mais **pas aligné à la frame 0 de chaque clip** (mesuré) |
| Temps | 25 fps | 30 fps, 60 frames |

**Étapes de la conversion :**

1. **Doigts :** 6D → matrice, transposée, puis axis-angle, **moins la pose moyenne de la main MANO** (HandX est relatif à la main moyenne).
2. **Orientation du poignet :** cinématique directe SMPL-X (forme par défaut, `global_orient` et `transl` fixes de HandMDM). On obtient la rotation globale du poignet = produit des rotations bassin → colonne → clavicule → épaule → coude → poignet.
3. **Position du poignet :** même cinématique directe. Puis `transl` MANO = position du poignet − joint racine MANO au repos.
4. **Repère canonique :** axes du **corps du signeur** (x = sa gauche → sa droite, z = haut, y = devant lui), origine = milieu des poignets à la frame 0. On y exprime positions et orientations.
5. **Temps :** 25 → 30 fps (interpolation linéaire des positions, slerp des rotations).

**Code :** `data/bobsl_to_handx.py` (`BobslToHandX`). Deux détails d'implémentation :
- le repère local de la main SMPL-X peut différer de celui de MANO d'une rotation fixe D. On la mesure une fois sur les deux mains au repos (alignement de Kabsch des joints), puis orientation du poignet = C·G·D et doigts = Dᵀ·R·D ;
- **auto-vérification** : on refait passer nos 198D dans MANO et on compare aux joints de la main SMPL-X (seules les longueurs des os diffèrent, quelques mm attendus). Script : `data/check_bobsl_to_handx.py` (+ GIFs).

**Vérification sur 50 clips `test_seen`** (`data/check_bobsl_to_handx.py`) :
- décalage SMPL-X → MANO : 2 à 4° (faible, comme attendu) ;
- MANO (nos 198D) vs joints SMPL-X : 13–14 mm, **identique sur tous les clips** (max ≈ moyenne). Une erreur de pose varierait d'un clip à l'autre : c'est donc la **différence de taille** entre la main SMPL-X et la main MANO moyenne (betas = 0), pas une erreur de conversion. Sans effet sur les 198D, qui ne contiennent pas les betas ;
- frame 0 : poignet → doigts = (0.09, 0.66, 0.17), comme HandX (0.06, 0.68, −0.15) ; poignet gauche → droit = (0.53, 0.25, 0.57) : x positif comme HandX, mais la main droite (dominante) est souvent levée alors que la gauche reste basse, d'où la composante z. C'est une vraie différence de domaine, pas un problème de repère.

**Conversion de tout BOBSL3DT** (`data/convert_bobsl3dt.py`, job array `jobs/convert_bobsl3dt.sbatch`) :
- unité = **segment** (épisode, début, fin) : plusieurs annotations peuvent partager le même extrait, converti une seule fois. Clé LMDB `<épisode>/<début>-<fin>`, retrouvable depuis n'importe quelle annotation ;
- 32 morceaux en parallèle sur la partition CPU, puis une étape `merge` qui assemble un seul LMDB `datasets/bobsl3dt_198d/lmdb` (float16, comme la source), avec moyenne/écart-type des 198D sur les frames du train ;
- les clips dont le LMDB source n'a pas toutes les frames sont écartés et listés (`failed_shard_*.txt`), car le loader d'origine les tronquerait sans prévenir ;
- les frames passent par SMPL-X **par paquets de clips** (les frames sont indépendantes), même résultat que clip par clip (vérifié) mais beaucoup plus rapide ;
- `splits/` contient train, **val (= all − train, absent de la release)**, test_seen et test_unseen.
- test de vitesse : 26 segments/s par tâche de 4 cœurs, 6 Ko par segment → environ 30 min par morceau, ~8 Go au total (×2 avec les morceaux avant fusion) ;
- stockage dans **`/scratch/PERSO/tpalagi-24/bobsl3dt_198d`** (le home est à 80 % de son quota de 100 Go), relié par le lien `datasets/bobsl3dt_198d`. Scratch purge les fichiers non lus depuis 30 jours : sans risque, la conversion se relance en une commande ;
- **résultat (20/12, jobs 1172958 + 1172959)** : 32 morceaux terminés (19–24 min chacun, ~4 h au total à 4 jobs CPU simultanés), **1 312 793 segments convertis, 2 écartés** (frames manquantes), 24,3 M frames à 30 fps (≈ 225 h, 0,6 s par segment en moyenne), LMDB de 9,3 Go. Statistiques sur les 21,9 M frames du train. Splits : train 1 180 777, val 131 562, test_seen 722, test_unseen 87 keyids ;
- relecture du LMDB final (`python -m data.convert_bobsl3dt check`, 21/12) : **val, test_seen et test_unseen complets** ; en train, seules les 12 annotations des 2 segments écartés manquent (2 keyids, à filtrer dans le loader). Aucun NaN, aucune dimension morte (écart-type 0,04 à 0,57 ; translations ≈ 4–5 cm) ;
- **longueurs à 30 fps : médiane 16 frames (0,5 s), p95 32, max 591 ; 99,9 % ≤ 60 frames**, donc bien plus court que les clips HandX (60 frames).

**Mesures sur 50 séquences test HandX** (`data/check_handx_conventions.py`) : on repasse les paramètres MANO publiés dans MANO et on compare aux positions publiées.
- `flat_hand_mean=False` : erreur **6 mm** ; `True` : 33 mm. → HandX est relatif à la main moyenne (notre `3d_mano_plot.py` est correct). Les 6 mm restants viennent de ce que les paramètres MANO de HandX sont ajustés après coup sur les positions (papier, §5).
- Inverser x et y : erreur de 38 cm. → paramètres MANO et positions sont dans le même repère.
- Distance entre poignets : 0.25 → **mètres**.
- Frame 0 de chaque clip : x moyen (0.73, 0, 0.12), y moyen (0.06, 0.68, −0.15), forte dispersion : les axes ne sont alignés qu'en moyenne.
- **Origine : le poignet droit à la frame 0** (corrigé le 25/12). C'est la règle du code de HandX pour ARCTIC (`window - window[0, 1, 0]`, [split_skeleton.py](https://github.com/handx-project/HandX/blob/main/data/processing/ARCTIC/split_skeleton.py)), et nos mesures collent : milieu des poignets en moyenne à (−0.081, 0, −0.017), soit la moitié du vecteur moyen entre les poignets. J'avais d'abord lu cette mesure comme « milieu des poignets ≈ 0 », à tort.

**Choix du repère pour BOBSL3DT :** les axes du corps du signeur plutôt que ceux des poignets. Ils sont stables (un repère défini par les poignets tourne dès qu'une main se lève) et correspondent en moyenne au repère HandX (z haut, x de gauche à droite, mains devant). **Erreur connue** : l'origine est au milieu des poignets à la frame 0, alors que HandX la met sur le poignet droit (≈ 12 cm d'écart). Sans effet à l'intérieur de BOBSL3DT (c1, juge BOBSL3DT : même convention partout). Pour HandX, `move_origin(x, "right_wrist")` corrige après génération, sans réentraînement. c3 apprend avec les deux conventions : ses scores restent valables, mais c'est une limite à signaler.

## 4. Le texte

- **HandMDM utilise CLIP ViT-B/32 :** **un seul vecteur de 512 dimensions par phrase**, encodeur gelé.
  Ce vecteur est normalisé avec les statistiques texte, puis passé au denoiser comme **un token**.
- **Texte vide `""` :** son embedding CLIP sert de condition « sans texte » pour le guidage (CFG).
- **Choix initial (validé par Léore), abandonné après mesure (voir plus bas) :** BOBSL3DT en phrase libre, HandX par le gabarit à 3 champs fusionnés en une phrase.
  On vérifie que le texte fusionné tient dans la limite CLIP de 77 tokens, car CLIP coupe la fin, c'est-à-dire la partie « Interaction ».
- **Embeddings CLIP de HandX** (`data/handx_clip_embeddings.py`, port de `save_text_embeddings` de HandMDM) : stockés dans `datasets/handx_clip/` (notre espace, car celui de Yanic n'est pas en écriture), **au format HandMDM** : un même `TextEmbeddings` lit donc BOBSL3DT et HandX. On encode le texte fusionné **et** les 3 champs séparément, pour pouvoir choisir le format (1 phrase ou 3 tokens) sans recalculer. Le script mesure aussi la part de textes coupés à 77 tokens.
- **Mesure (2026-12-20) : le texte fusionné ne tient pas dans CLIP.** Longueur en tokens CLIP (limite 77, au-delà CLIP coupe la fin) :

  | Textes | Médiane | 95ᵉ centile | Coupés |
  |---|---|---|---|
  | HandX fusionné | 142 | 306 | **90,6 %** |
  | HandX main gauche seule | 52 | 117 | 19,5 % |
  | HandX main droite seule | 48 | 111 | 18,5 % |
  | HandX interaction seule | 41 | 96 | 10,7 % |
  | BOBSL3DT (référence) | 49 | 75 | 4,1 % |

  Avec le format fusionné, CLIP ne lit en général que la main gauche et le début de la main droite : **l'interaction est presque toujours perdue**. **Nouveau choix (2026-12-20) : pour HandX, 3 champs → 3 tokens CLIP** (gauche, droite, interaction ; le denoiser accepte déjà une séquence de tokens texte avec masque). L'interaction n'est plus perdue ; il reste 10 à 20 % de champs coupés en fin de description. Embeddings déjà calculés (1 756 684 textes uniques, train + test). Repli possible : une phrase par token (plus aucune coupure). BOBSL3DT reste à 1 token. Pour le zero-shot (b), le modèle officiel n'accepte qu'un token : texte fusionné coupé à 77 tokens, limite à signaler.
- **Observation :** les embeddings HandX normalisés avec les statistiques BOBSL ont un écart-type d'environ 1,7 au lieu de 1. Ils sont donc hors distribution pour le modèle officiel.
- **Avis de Léore sur la limite de 77 tokens (mail, 25/12) :**
  - entraînement : notre choix est valide. T5 (sans limite stricte à 77 tokens) serait une option si on réentraînait tout ; **non retenu**, car c1 et c2 sont finis et c3 est en cours ;
  - test zero-shot avec textes coupés : solution correcte (faite, §7 (b)) ;
  - **facultatif, intéressant** : faire reformuler les textes du test HandX par un LLM (Qwen) sous la limite, avec des textes BOBSL3DT en exemples de style. Prévu ainsi : Qwen tourne **sur le cluster** (accord BBC), le modèle reçoit le texte reformulé, **le juge garde le texte HandX complet**, pour rester comparable à la version coupée et à c2. À faire après la vérification de l'origine des clips (§7), pour ne relancer le test qu'une fois.
- **Option suggérée par Léore (facultative) :** un LLM découpe les textes BOBSL3DT en 3 champs (gauche / droite / interaction), et on conditionne sur **3 tokens CLIP** au lieu d'un.
  Le denoiser accepte déjà une séquence de tokens texte avec un masque, donc **l'architecture ne change pas** : seule la préparation du texte change.
  L'expérience consiste à comparer 1 phrase et 3 champs, à données égales.

---

## 5. Le modèle HandMDM (porté dans `models/handmdm/`)

### 5.1 Denoiser : transformer encodeur (`denoiser.py`)

Il reçoit une séquence de tokens et prédit le mouvement propre :

```
[ token de pas de diffusion t | token(s) texte | 2 registres | frame 1 … frame T ]
```

- **Projections d'entrée :** chaque frame (`nfeats` = 274 pour BOBSL ou 198 pour notre format) est projetée en 512 dimensions, le texte aussi (512 → 512).
  Le pas de diffusion `t` passe par un encodage sinusoïdal suivi d'un MLP.
- **Registres :** 2 tokens appris, sans signification fixe, qui servent de « mémoire » au transformer.
- **Encodage de position sinusoïdal** ajouté à tous les tokens.
- **Transformer :** 8 couches, dimension 512, 8 têtes d'attention, feed-forward 2048, GELU, pre-norm, dropout 0,1.
- **Masque :** les frames de padding et les tokens texte vides sont ignorés par l'attention.
- **Sortie :** on ne garde que les tokens des frames, et une couche linéaire les ramène à `nfeats`.

**Passer de BOBSL (274D) à notre format (198D) ne change que `nfeats`.** Le reste de l'architecture est identique.

### 5.2 Diffusion gaussienne (`diffusion.py`, `schedule.py`)

- **Bruitage :** DDPM avec une schedule cosinus (s = 0,008) et **T = 100 pas**.
- **Le modèle prédit x₀** (le mouvement propre), pas le bruit.
- **Perte :** MSE entre x₀ prédit et x₀ réel, sur des mouvements normalisés (moyenne/écart-type du train).
  La moyenne porte sur tous les éléments, **padding compris**, comme dans l'original.
- **Entraînement sans texte :** avec une probabilité de 0,05, le texte est remplacé par `""` (`drop_cond: 0.05`), ce qui permet le CFG.
- **Génération :** 100 pas de débruitage avec **CFG, guidance 15** :
  `x̂ = x̂_uncond + 15 · (x̂_cond − x̂_uncond)`.
  Particularité conservée : le sampler utilise la *variance* postérieure là où on attendrait sa racine, pour reproduire les résultats à l'identique.

### 5.3 Hyperparamètres d'entraînement officiels (`configs/` HandMDM)

| | Valeur |
|---|---|
| Batch | 128 |
| Optimiseur | AdamW (lr 1e-4, `configure_optimizers`), **sans scheduler** (lr constant) |
| Précision | fp32 (`trainer.yaml` ne fixe pas `precision`), 1 GPU |
| Époques | 300 |
| Durée des extraits | 0–3 s |
| Seed | 1234 |

On les garde **identiques** pour tous les modèles de l'expérience (c).

### 5.4 État du port

Le port a été vérifié numériquement contre le code original : mêmes clés de checkpoint (chargement `strict=True`), même perte, mêmes échantillons.
Ce qui a été retiré par rapport à l'original : Lightning, Hydra et STMC. L'encodeur CLIP est gardé **hors** du module de diffusion pour que le chargement strict fonctionne.

### 5.5 Inférence (`handmdm_inference.py`)

Porté de `inference.py`. Le modèle est construit à partir du `config.json` du checkpoint, puis les poids sont chargés avec `strict=True`.
Différences avec l'original :
- plusieurs textes par lot, pour pouvoir lancer tout le test HandX ;
- un seul `.npz` en sortie (mouvements `[N, T, 274]` + textes + paramètres) ;
- pas encore de rendu vidéo, qui viendra avec la conversion SMPL-X.

### 5.6 Entraînement 198D (`handmdm_train.py`, étape 8)

Port de `train.py` (Lightning + Hydra) en boucle PyTorch simple, même recette (§5.3) : AdamW 1e-4, batch 128, perte `diffusion_step` du port, `""` à 5 %, val à chaque époque, `last` + un checkpoint toutes les 25 époques. Seul `nfeats` change (274 → 198). `--datasets` choisit (c1) BOBSL3DT, (c2) HandX ou (c3) les deux ; `--bobsl-train-size` donne (c4).
- **Données** (`data/generation_dataset.py`) : mêmes index, filtre 0–3 s et val HandX mise de côté que l'évaluateur (§6.5), donc aucun modèle ne voit les clips de val. Texte : BOBSL3DT = 1 token CLIP (sa phrase) ; HandX = 3 tokens (gauche, droite, interaction d'une même paraphrase, §4) ; `""` = 1 token.
- **Statistiques** mouvement et texte calculées au départ sur le train (union des deux en c3), rangées dans les buffers du modèle comme dans HandMDM.
- **Batches d'un seul dataset** : en c3, les batches BOBSL3DT sont identiques à ceux de c1 (même padding ; la perte moyenne aussi sur le padding), et ne sont pas complétés à 60 frames par un clip HandX. HandX garde sa proportion naturelle (7 % des batches).
- **Val** : 4 096 keyids BOBSL3DT, 2 048 clips HandX, une perte par dataset, bruit à seed fixe (comparable d'une époque à l'autre).
- Le dossier de run se charge avec `handmdm_inference.build_diffusion` (strict) ; évaluation avec `handmdm_eval198.py` (§6.6).
- **Nombre d'époques = un plafond.** Le lr est constant, donc arrêter plus tôt ne fausse pas la recette. On garde `--epochs 300` et on choisit le checkpoint ensuite (val, juges). Checkpoints comparables à époque égale : c3 contre c1 (mêmes batches BOBSL3DT), et c3 contre c2 (même nombre de passages sur HandX).
- **c2 terminé** (job 1174302, 21/12) : 300 époques de 646 batches (194k pas), 8,8 it/s (modèle 114 ms par pas, données 0 ms : limité par le GPU), ≈ 1,2 min par époque, ≈ 6 h au total. Perte de val HandX : 0,269 (ép. 0), 0,129 (24), 0,116 (99), 0,113 (199), 0,110 (299). Elle baisse jusqu'au bout et ne remonte jamais, donc **pas de surapprentissage** ; l'essentiel du gain est fait avant l'époque 100. La val est sous le train, car le train inclut les 5 % de textes vides et le dropout.
- **c1** (job 1174303) : 9 223 batches par époque à 11,3 it/s (modèle 88 ms par pas, plus rapide que HandX), ≈ 14 min par époque, **≈ 69 h pour 300 époques**, donc 2 jobs de 36 h. **c3** : 9 869 batches, ≈ 15 min par époque, **≈ 75 h**, donc 3 jobs. Reprises enchaînées avec `sbatch --dependency=afterany:<job> … --resume` ; un job tué par la limite perd au plus l'époque en cours (`last.ckpt` à chaque époque).
- **Disque** : un checkpoint (poids et état d'AdamW) pèse ≈ 0,3 Go, soit ≈ 4 Go par run (12 checkpoints d'époque et `last`).

**Val de c1** (job 1174303, arrêté par la limite de 36 h à l'époque 156, normal ; suite 1174687, **terminé à l'époque 299** le 24/12) :

| Époque | 24 | 49 | 74 | 99 | 124 | 149 | 199 | 299 |
|---|---|---|---|---|---|---|---|---|
| Perte train | 0,0560 | 0,0548 | 0,0541 | 0,0537 | 0,0534 | 0,0532 | 0,0530 | 0,0530 |
| Perte val | 0,0651 | 0,0642 | 0,0650 | 0,0645 | 0,0644 | 0,0643 | 0,0645 | 0,0642 |

La val ne bouge plus depuis l'époque 49 (écarts de ± 0,0004, sans tendance), sans surapprentissage, jusqu'à la fin. Cela ne prouve pas que les mouvements générés ne progressent plus : pour décider d'arrêter c1 et c3 vers 150 époques, on compare les époques 74 et 149 avec le juge, sur la val BOBSL3DT, `--noise std`, guidances 2,5 / 5 / 10 / 15. **Règle fixée avant de voir les scores** : si le meilleur m2t R@1 et R@10 ne progressent pas de plus d'environ 1 point et que le FID est stable, on arrête à 150 ; sinon on va à 300. Si on arrête, comparer c3 à c2 à l'époque 149 aussi.

**Résultat** (époques 74 et 149 : job 1177397 ; époque 299 : job 1183597 ; P100, 4 095 clips, juge BOBSL, bruit corrigé, seed 1234) :

| Époque | Guidance | m2m R@1 | m2m R@3 | m2m R@10 | m2t R@1 | m2t R@10 | FID | Vitesse poignets / doigts |
|---|---|---|---|---|---|---|---|---|
| 74 | 2,5 | 29,6 | 43,7 | 57,9 | 51,0 | 79,5 | 0,22 | 0,58 / 0,46 |
| 74 | 5 | 32,3 | 47,8 | 60,8 | 58,1 | 81,9 | 0,25 | 0,67 / 0,49 |
| 74 | 10 | 31,4 | 49,7 | 62,3 | **60,6** | 82,9 | 0,27 | 0,81 / 0,61 |
| 74 | 15 | 29,2 | 49,8 | 63,1 | 59,1 | **83,0** | 0,29 | 0,94 / 0,70 |
| 149 | 2,5 | 26,9 | 51,1 | 64,1 | 39,0 | 78,6 | 0,23 | 0,53 / 0,35 |
| 149 | 5 | 25,6 | 52,0 | 64,9 | 49,2 | 81,9 | 0,23 | 0,59 / 0,37 |
| 149 | 10 | 26,7 | 48,1 | 63,5 | **53,1** | 83,3 | 0,24 | 0,70 / 0,43 |
| 149 | 15 | 28,2 | 46,1 | 63,7 | 52,1 | **84,3** | 0,26 | 0,80 / 0,48 |
| 299 | 5 | 30,9 | 48,7 | 61,0 | 58,6 | 80,3 | 0,24 | 0,58 / 0,42 |
| **299** | **10 (retenue)** | **34,2** | **47,8** | **60,1** | **61,3** | **81,3** | **0,25** | **0,69 / 0,50** |
| 299 | 15 | 33,9 | 47,4 | 59,8 | 60,0 | 81,6 | 0,26 | 0,80 / 0,58 |

- **Règle appliquée : on continue c1 et c3 jusqu'à 300 époques.** Le meilleur m2t R@10 gagne 1,4 point (83,0 → 84,3), au-dessus du seuil d'environ 1 point, alors que l'arrêt demandait que R@1 **et** R@10 stagnent. Meilleur FID stable (0,22 → 0,23).
- **Résultat serré et mitigé** : le meilleur m2t R@1 baisse (60,6 → 53,1), le m2m R@1 aussi (32,3 → 28,2), le m2m R@3 et R@10 montent d'environ 2 points. Un seul seed : +1,4 point dépasse à peine l'incertitude. Rien ne dit donc que 300 sera nettement meilleur que 150 ; on suit la règle fixée à l'avance, et c1, c2 et c3 seront comparés à la même époque que le papier (300).
- **c1 noté à l'époque 299, guidance 10.** Règle fixée avant les scores : guidances 5 / 10 / 15 (2,5 n'est jamais la meilleure en m2t), meilleur m2t R@1 et, à moins d'environ 1 point, la vitesse la plus proche du réel. 10 devance 15 de 1,3 point ; choix serré (15 a un R@10 supérieur de 0,3 et des vitesses plus proches du réel).
- **Pas de gain visible entre 74 et 299 époques** (meilleur m2t R@1 : 60,6 / 53,1 / 61,3 ; R@10 : 83,0 / 84,3 / 81,6 aux époques 74 / 149 / 299). D'un checkpoint à l'autre, le score varie donc de 8 points en R@1 et 3 en R@10, bien plus que d'un seed à l'autre. **Conséquence, fixée avant le test** : entre c1, c3 et l'officiel, un écart plus petit que cela ne sera pas présenté comme une vraie différence.
- **Test** : `test_seen`, guidance 10, 3 seeds, P100, comme l'officiel (résultat §7). `test_unseen` (87 clips, ± 5 points) plus tard, pour tous les modèles à la fois.
- **300 époques chez HandMDM est un plafond de configuration** (`max_epochs`), et leur code public s'entraîne sans validation : il ne montre pas que 300 soit nécessaire. Une époque de BOBSL3DT fait 9 223 pas, contre 646 pour HandX : c1 à 150 époques (1,4 M de pas) a déjà fait 7 fois plus de pas que c2 à 300 (0,19 M).

---

## 6. Évaluation

### 6.1 THMR (évaluateur officiel BOBSL3DT)

- **Ce que c'est :** une adaptation de **TMR** (text-to-motion retrieval) aux mains.
  Un encodeur de mouvement et un encodeur de texte (transformers « ACTOR-style » : 6 couches, 4 têtes, latent 256, VAE) projettent mouvement et texte dans **le même espace**, appris par perte contrastive.
- **Métriques :**
  - **R@k** (k = 1, 2, 3, 5, 10) : on encode les mouvements générés et les textes, puis on regarde si le bon texte, ou le bon mouvement réel, est parmi les k plus proches.
    Il y a deux protocoles : mouvement → texte, et mouvement généré → mouvement réel.
  - **FID :** distance entre la distribution des latents des mouvements générés et celle des mouvements réels.
- **Entrée :** le checkpoint fourni (`tmr_bobsl3dt`) prend **les 274D complets** (`nfeats: 274`), c'est-à-dire corps, mains, mâchoire et expression.
  `eval.py` sait aussi gérer des variantes à 180D, 216D ou 258D, qui ne sont pas utilisées ici.
  Son encodeur de texte prend les embeddings de tokens de **DistilBERT** (`distilbert-base-uncased`, 768D, non poolés), et non CLIP. Ils sont calculés à la volée car ils ne sont pas fournis dans les annotations.
  → **Il ne peut pas évaluer des mouvements en 198D.**

### 6.2 Évaluateur HandX

Encodeur de type TMA sur les positions des articulations `[60, 2, 21, 3]`. Il donne FID, R-precision, diversité, et des métriques de contact.

### 6.3 Règle donnée par Léore

Ne **jamais** évaluer un dataset avec un modèle de retrieval entraîné sur l'autre : l'écart de domaine fausse les scores.

### 6.4 Reproduction du Table 2 : ce que fait `eval.py`

1. **Données :** split `test_unseen` de `bobsl3dt_test_manually_cleaned_phon_ms`. Chaque exemple fournit son mouvement réel et **son premier texte**.
2. **Génération :** un mouvement par exemple, **de la même longueur que le mouvement réel**, avec guidance 15 et une seed fixée.
3. **Encodage THMR :** les mouvements réels et générés sont d'abord **normalisés avec les statistiques de HandMDM**, puis encodés par l'encodeur de mouvement de THMR. On garde la moyenne du latent, sans tirage aléatoire.
   Les textes uniques sont encodés par l'encodeur de texte de THMR (tokens DistilBERT, 768D).
4. **Métriques :**
   - **m2m R@k :** pour chaque mouvement généré, rang du mouvement réel associé parmi tous les mouvements réels. Les mouvements qui ont le même texte comptent tous comme bonne réponse, et les égalités sont moyennées.
   - **m2t R@k :** rang du bon texte parmi les textes uniques.
   - **FID :** entre les latents réels et générés, normalisés à la norme 1.
   - **Références de l'évaluateur** (ajoutées dans notre script) : `gt_m2t` = R@k des mouvements *réels* vers leurs textes (le meilleur score qu'on puisse espérer), et `gt_FID_halves` = FID entre deux moitiés des mouvements réels (le plancher du FID).
   - `eval.py` calcule aussi des scores de fluidité (accélération, jerk via SMPL-X), qui ne sont pas indispensables pour R@k et FID.

**Options ajoutées** (sans elles, mouvements et scores identiques au bit près à avant, vérifié en local) :
- `--noise std` : bruit du sampler corrigé (§7, c2), résultats dans `..._std` ;
- `--dataset bobsl3dt --split val` : 2 048 clips de val de 0 à 3 s, tirés une fois pour toutes (val = all − train, car `val.txt` manque dans les données officielles), pour choisir la guidance sans regarder le test ;
- plusieurs bruits, guidances et seeds en un seul job ;
- `acceleration` : même calcul sur les changements de vitesse ; nettement au-dessus de `speed`, les mouvements tremblent ;
- `speed` : à quel point les mouvements générés bougent par rapport aux vrais (variation moyenne d'une frame à l'autre, médiane sur les 274 dimensions ; 1 = comme les vrais, 0 = figé).

### 6.5 Protocole retenu

| Usage | Évaluateur |
|---|---|
| (a) reproduction du Table 2 | **THMR officiel** (274D), pour comparer aux chiffres du papier |
| (b), (c), et l'axe 2 | évaluateurs 198D, même architecture que THMR/TMR (voir ci-dessous) |
| référence HandX | on rapporte aussi l'évaluateur HandX officiel, pour se comparer à leur papier |

Léore propose deux options (mail) : **un évaluateur par dataset** (THMR réentraîné en 198D sur BOBSL3DT, et un pour HandX), ou **un évaluateur commun** entraîné sur les deux. Aucune n'est meilleure a priori : nos comparaisons se font toujours à l'intérieur d'un même test (c3 contre c1 sur le test BOBSL3DT, etc.), donc les deux conviennent. Le commun donne une seule règle pour tous les modèles ; un spécialiste peut être plus fin dans son domaine (HandX ne pèse que 7 % des données du commun).
→ **On mesure au lieu de deviner.** Le code est le même (`--datasets`) : on entraîne le commun, BOBSL3DT seul et HandX seul (peu coûteux), et pour chaque dataset on garde le juge qui retrouve le mieux les textes des vrais mouvements sur la **val** (mêmes keyids/clips de val pour tous). À égalité, le commun. Le juge BOBSL3DT seul sert aussi à **valider** notre port contre THMR (mêmes données et textes : `gt_m2t` sur `test_unseen` attendu proche de 34,5 / … / 79,3).

**Entraînement (`tmr_train.py`) :** recette de TMR telle quelle (6 couches, latent 256, VAE, pertes reconstruction + KL + latent + InfoNCE ×0,1, température 0,1, filtrage des faux négatifs par similarité MPNet, AdamW 1e-4, batch 32). Textes : tokens DistilBERT (768D) + phrases MPNet, calculés sur GPU à chaque batch. Validation à chaque époque, par dataset : 4 096 keyids de val BOBSL3DT, 2 048 clips HandX mis de côté (HandX n'a pas de val). Annotations BOBSL3DT de 0 à 3 s en train/val (comme HandMDM), toutes en test. HandX : texte fusionné « Left hand: … Right hand: … Interaction: … » en entier (DistilBERT lit 512 tokens), une paraphrase au hasard en train.
Ajouts pour le commun : **normalisation unique** (moyenne/écart-type sur les frames de train des deux datasets) ; **chaque batch vient d'un seul dataset**, sinon les négatifs d'un exemple HandX seraient surtout des exemples BOBSL, trivialement différents, et le juge apprendrait mal à distinguer deux gestes HandX entre eux (or le R@k se mesure à l'intérieur d'un test).
**Config de THMR** (`config.json` du checkpoint) : batch 32 **par GPU sur 8 GPU** (2 nœuds × 4), 200 époques, mêmes textes (DistilBERT + MPNet), pas de filtre de durée indiqué. Hors de portée (≈ 300 h sur une 3090) : on garde la recette TMR mono-GPU (batch 32) et on arrête quand la val plafonne. Partition 3090 : 2 jours, mais la QOS limite à 36 h par job ; au-delà, `--resume`.

**Test de vitesse (21/12, 2 000 pas, commun) :** 7,2 it/s, soit ≈ 90 min par époque (36 892 batches BOBSL3DT + 2 584 HandX). Après 2 000 pas seulement, BOBSL3DT `test_unseen` vrais mouvements → textes : R@1 14,9, R@10 57,5 (THMR : 34,5 / 79,3), en bonne voie. **HandX test au niveau du hasard** (R@10 0,19 % sur 9 648 textes) alors que la val HandX apprend (t2m R@10 32 % sur 2 048) : diagnostic :
- `data/check_handx_splits.py` : **les données de test sont saines**. Poignet − translation constant à 2–3 mm sur un clip dans les deux splits (donc MANO, positions et textes vont ensemble), mêmes distributions des 198D (0 ± 1 en unités du train), mêmes longueurs (60) et 5 paraphrases ;
- **cause trouvée : le filtre des faux négatifs de TMR.** TMR retire de la perte contrastive les négatifs dont le texte a un cosinus MPNet > 2 × 0,8 − 1 = 0,6 avec le bon texte, et compte juste en val tout texte ≥ 0,95. Mesure (`data/check_text_similarity.py`, 2 000 textes) : HandX, gabarit long commun, cosinus médian **0,91** entre deux clips quelconques (p10 0,86), donc **100 % des négatifs retirés** → perte contrastive exactement 0, sans gradient (vérifié) : le juge n'a rien appris à distinguer en HandX. Et 4 % des textes ≥ 0,95 : ~83 textes « justes » par mouvement en val, d'où un R@10 au hasard de 34 %, ce qu'on observait (32 %). BOBSL3DT : cosinus médian 0,74, 94,5 % des négatifs retirés (29 sur 31), mais c'est le réglage de THMR, qui apprend quand même (R@1 34,5) ; ≥ 0,95 : 0,12 %.
- **correction : seuils par dataset.** BOBSL3DT garde ceux de THMR (0,8 / 0,95), pour rester comparable à THMR. HandX : pas de filtrage en entraînement, R@k de val sur le texte exact (comme le test) ; ses textes sont tous distincts (2 000 / 2 000) et MPNet ne peut pas séparer deux clips sous le gabarit. Le log affiche la perte contrastive par dataset (0 = plus de négatifs). Le checkpoint du test de vitesse ne vaut rien pour HandX (réévalué sur le texte exact : val R@1 0,05 / R@10 0,68, hasard 0,05 / 0,49). **Correction vérifiée** (juge HandX seul, 21/12) : perte contrastive HandX ≈ 1,9 (et non 0), val après 1 époque R@1 1,66 / R@10 11,5, soit ~20 fois le hasard ; 5,7 it/s (texte 82 ms, modèle 93 ms par pas), ≈ 8 min par époque.

Depuis : textes BOBSL3DT encodés une fois et gardés sur GPU, comme les embeddings précalculés de TMR (mêmes pertes, vérifié), MPNet plus calculé sur HandX, et temps par pas affiché (données / texte / modèle).

**Juge HandX entraîné** (job 1174196, 100 époques, 12 h 42, terminé sans erreur). Vrais mouvements → textes (m2t) :

| | Textes | R@1 | R@3 | R@10 | Hasard R@1 / R@10 |
|---|---|---|---|---|---|
| val, époque 4 | 2 048 | 19,7 | 37,7 | 63,4 | 0,05 / 0,49 |
| val, époque 29 | 2 048 | 60,4 | 80,9 | 93,3 | |
| val, époque 59 (non sauvegardée) | 2 048 | 68,4 | 85,3 | 94,8 | |
| **val, époque 74 (retenue)** | 2 048 | **66,9** | **83,1** | **94,0** | |
| val, époque 99 (`last`) | 2 048 | 64,3 | 82,1 | 93,4 | |
| test, époque 99 (`last`) | 9 648 | 45,7 | 64,9 | 81,8 | 0,01 / 0,10 |

- La val plafonne vers l'époque 55. Lancé avec `--save-every 25`, le juge n'a gardé que les époques 24, 49, 74 et 99. **On prend `epoch=74`**, le meilleur R@1 m2t de val parmi elles (49 : 65,8 ; 99 : 64,3). C'est 1,4 point sous la meilleure époque vue (59), pour une incertitude d'environ 1 point sur 2 048 clips : pas de quoi réentraîner.
- Le test paraît plus bas que la val, mais il compte 4,7 fois plus de textes à départager : les deux ne se comparent pas directement.
- Le m2t du test est la **référence haute** pour les mouvements générés sur HandX  : **47,5 / 67,1 / 83,0** (R@1 / R@3 / R@10) avec `epoch=74`, un peu mieux que `last`. FID entre deux moitiés du test réel : 0,006 (plancher).

Point important pour BOBSL3DT : beaucoup de keyids partagent le même texte. Dans un batch, ce sont de faux négatifs, et c'est le filtrage MPNet qui les retire de la perte contrastive.

**Juge BOBSL3DT entraîné** (job 1174233, 20 époques, 17 h 13, terminé sans erreur le 22/12). Vrais mouvements → textes (m2t), `last` (époque 19), chaque texte compté une fois :

| Test | Exemples | Notre juge (198D, mains) R@1 / R@10 | THMR du papier (274D, corps + visage) | FID entre moitiés |
|---|---|---|---|---|
| `test_seen` | 722 | 19,5 / 56,9 | 24,9 / 63,2 | 0,10 |
| `test_unseen` | 87 | 21,8 / 67,8 | 34,5 / 79,3 | 0,60 |

- Un peu sous THMR, comme attendu : il ne voit que les mains, et s'entraîne moins (1 GPU, 20 époques). **Retenu, avec `last`** : la perte de val ne bouge plus (0,252 / 0,250 / 0,252 aux époques 15–17).
- La val BOBSL3DT ne sert pas à choisir l'époque : ses textes répétés (faux négatifs comptés justes au-dessus de 0,95 seulement) font sauter le R@1 t2m (34 → 41 → 25) et abaissent le m2t.
- `test_unseen` : 87 clips, donc FID entre moitiés élevé (0,60) et ±5 points de R@1. Pour comparer c1 et c3, **`test_seen` d'abord** ; `test_unseen` reste celui du Table 2.

### 6.6 Évaluer nos modèles 198D (`handmdm_eval198.py`)

Même protocole que `eval.py` (§6.4) : un mouvement par exemple de test, à partir de son premier texte et de la longueur du vrai mouvement, puis m2m, m2t et FID avec le code déjà porté (`compute_metrics`). `handmdm_eval.py` (Table 2, 274D) reste à part. Ce qui change :
- **Deux lectures du même exemple** : le générateur reçoit ses tokens CLIP (HandX : gauche, droite, interaction), le juge lit le texte fusionné de la même paraphrase.
- **Normalisation du juge** avec ses propres statistiques, et non celles du générateur (différentes entre c1, c2 et c3).
- **`""` complété à 3 tokens** pour un modèle entraîné sur HandX seul. À l'entraînement, un texte supprimé est complété comme le reste de son batch, et ces positions décalent celles des frames. Avec le token seul de `eval.py`, la sortie sans texte serait fausse (écart max 1,3 pour un écart-type de 1,03, contre 0 avec la complétion), et la guidance multiplierait l'erreur par 14.
- **Guidance** : 15 a été choisie par HandMDM pour BOBSL3DT. Pour HandX, on compare plusieurs valeurs **sur la val** (§7), puis un seul passage sur le test.
- **Bruit du sampler** : `--noise variance` (HandMDM, défaut) ou `std` (taille correcte, voir §7, c2). Résultats rangés à part (`..._std`).
- **Mesures de mouvement** (`data/motion_stats.py`) affichées à côté des scores : vitesses et écartement de départ, généré / réel. Le juge ne les voit pas.
- **Plusieurs checkpoints** (`--ckpt epoch=074 epoch=149`) en un seul job, sur les mêmes clips et les mêmes seeds.
- **Refusé** : un juge sur un dataset qu'il n'a pas vu (§6.3).
- **Modèles entraînés sur BOBSL3DT seul (officiel, c1) sur HandX** : ils ne connaissent qu'un token de texte, donc ils reçoivent le texte fusionné en un token, coupé par CLIP à 77 tokens (§4).
- **HandMDM officiel** (274D, 25 fps) : il génère 51 frames à 25 fps pour couvrir les 60 frames à 30 fps d'un clip HandX, puis `BobslToHandX` (§3) convertit en 198D et on coupe à la longueur réelle. Juge, vrais mouvements et métriques : exactement ceux de c2.
- **Rang du bon texte pour tous les clips** (généré et réel) dans `ranks_seed<S>.npz`, pour l'analyse des échecs par type de texte.
- 200 mouvements générés et réels sont gardés par run pour les visualisations, avec le rang que le juge donne au bon texte (1 = premier).

**Regarder les mouvements** (`handmdm_visualize198.py`, partition CPU) : GIFs réel | généré côte à côte (`Mano3DPlot` de Yanic) avec le texte complet, sur des exemples au hasard, les mieux ou les moins bien classés par le juge (`--pick`). Affiche aussi, sur les 200 mouvements, la vitesse et l'accélération des poignets et des doigts, réel contre généré : vitesse trop basse = mains figées, accélération trop haute = tremblements ; et la distance entre les poignets à la première frame.

**HandMDM officiel** (`handmdm_visualize.py`, partition CPU, rien n'est regénéré) : trois panneaux, réel | papier | bruit corrigé, à partir des mouvements déjà enregistrés par `handmdm_eval.py`, convertis en deux mains MANO (§3 : les bras et le visage ne sont pas montrés, forme de main moyenne). Réussites et échecs selon le rang THMR du bon texte **avec le bruit corrigé** (`--pick best worst`, un exemple par texte), plus des clips au hasard, le seul choix qui ne favorise aucune version. Ralenti 3 fois : un signe dure environ une demi-seconde. Affiche aussi vitesses et accélérations des poignets et des doigts sur tout le split.

Vérifié en local sur données factices : `gt_m2t` et `gt_FID_halves` identiques à ceux de `tmr_train.py` ; mêmes mouvements que le code d'origine avec 1 token ; vrais mouvements donnés comme générés → m2m R@1 100, FID 0.

---

## 7. Les expériences

| # | Modèle (entraîné sur) | Testé sur BOBSL3DT | Testé sur HandX | Ce qu'on apprend |
|---|---|---|---|---|
| (a) | HandMDM officiel (BOBSL3DT, 274D) | THMR : R@k, FID | — | notre code reproduit-il le papier ? |
| (b) | HandMDM officiel, sorties converties en 198D | évaluateur commun | évaluateur commun + HandX | où échoue un modèle « langue des signes » sur des gestes du quotidien ? |
| (c1) | HandMDM 198D, BOBSL3DT seul | évaluateur commun | évaluateur commun | référence dans le format commun |
| (c2) | HandMDM 198D, HandX seul | évaluateur commun | évaluateur commun | référence HandX + transfert inverse (étape 5 du sujet) |
| (c3) | HandMDM 198D, BOBSL3DT + HandX | évaluateur commun | évaluateur commun | **combiner aide-t-il ?** |
| (c4) | HandMDM 198D, sous-ensemble de BOBSL3DT | évaluateur commun | évaluateur commun | coût de la réduction de BOBSL, si elle est nécessaire pour le calcul |
| opt. | (c3) avec les textes BOBSL3DT en 3 champs | évaluateur commun | évaluateur commun | le découpage du texte aide-t-il ? |

**Résultat (a)** — 2026-12-15, job SLURM sur RTX 3090, commit `1e1bc6c`, seed 1234, guidance 15, `test_unseen` = **87 exemples** (même filtrage split ∩ annotations que l'original) :

| | R@1 | R@2 | R@3 | R@5 | R@10 | FID |
|---|---|---|---|---|---|---|
| m2m (génération → mouvements réels) | 20.69 | 33.33 | 40.23 | 48.28 | 60.92 | 0.389 |
| m2t (génération → textes) | 29.89 | 48.28 | 56.32 | 64.37 | 75.86 | |
| référence : vrais mouvements → textes | 34.48 | 49.43 | 56.32 | 65.52 | 79.31 | 0.514 (deux moitiés du réel) |

**Comparaison au papier** (Table 2, ligne LLM(Phonology+HMS), colonne Unseen, sous-colonne de droite = textes de test Phonology+HMS ; le papier donne aussi 87 exemples unseen et 722 seen) :

| | R@1 (m2m) | R@3 (m2m) | FID |
|---|---|---|---|
| papier (moyenne ± écart-type sur plusieurs seeds) | 17.53 ± 2.2 | 36.20 ± 2.6 | 0.40 |
| nous (1 seed) | 20.69 | 40.23 | 0.39 |

FID identique ; R@1 et R@3 environ 1.5 écart-type au-dessus, soit 3 à 4 exemples sur 87 (1 exemple = 1.15 point). Compatible avec la variance d'une seule seed ; à confirmer en moyennant plusieurs seeds.

**Résultat final (a) sur 5 seeds** (1234–1238, jobs 1159994/1159995, aucune erreur ; moyenne ± écart-type numpy) :

| | R@1 (m2m) | R@3 (m2m) | FID |
|---|---|---|---|
| seen (722) — papier | 21.68 ± 0.3 | 34.18 ± 0.6 | 0.16 |
| seen (722) — nous | 22.27 ± 1.11 | 35.07 ± 0.47 | 0.16 |
| unseen (87) — papier | 17.53 ± 2.2 | 36.20 ± 2.6 | 0.40 |
| unseen (87) — nous | 20.92 ± 3.59 | 40.23 ± 1.26 | 0.40 |

**Conclusion : le Table 2 est reproduit.** FID identique sur les deux splits. Sur seen, R@1 et R@3 à moins d'1 point (4 à 6 exemples sur 722). Sur unseen, nous sommes 3 à 4 points au-dessus, soit 3 exemples sur 87, dans la variance des seeds (R@1 varie de 17.2 à 27.6 d'une seed à l'autre). Plancher du FID (réel vs réel, deux moitiés) : 0.09 sur seen, 0.51 sur unseen ; le FID n'est donc interprétable que sur seen.

Lecture : les générations sont presque aussi bien reconnues par THMR que les vrais mouvements (m2t R@10 = 75.9 contre 79.3). Le FID génération/réel est sous le FID réel/réel entre deux moitiés : avec 87 exemples, le FID est très bruité. À comparer au Table 2 du papier. `32.npy` manquait : les textes ont été encodés à la volée avec CLIP ViT-B/32, le même modèle que les auteurs, donc l'écart attendu est de l'ordre de l'arrondi.

**(a bis) HandMDM officiel avec le bruit corrigé** (val et test faits) : la correction qui aide c2 (plus bas) aide-t-elle aussi le modèle du papier, sans réentraînement ? Protocole : sur la val BOBSL3DT, mêmes guidances (1 à 20) pour les deux bruits ; puis un seul passage sur `test_seen` et `test_unseen`, 5 seeds, avec la meilleure guidance de chaque bruit. Choisir la guidance des **deux** côtés évite d'attribuer au bruit un gain dû à la guidance (15 est le réglage du papier).

Val BOBSL3DT, 2 048 clips, THMR, seed 1234 (job 1177400, P100) :

| Bruit | Guidance | m2m R@1 | m2m R@3 | m2m R@10 | m2t R@1 | m2t R@10 | FID | `speed` |
|---|---|---|---|---|---|---|---|---|
| HandMDM | 1 | 15,9 | 27,2 | 44,2 | 17,9 | 45,5 | 0,52 | 0,04 |
| HandMDM | 5 | 26,1 | 36,9 | 54,5 | 32,3 | 61,1 | 0,36 | 0,07 |
| HandMDM | 10 | 27,3 | 39,8 | 54,9 | 33,5 | 62,8 | 0,32 | 0,12 |
| **HandMDM** | **15** | **27,8** | **40,4** | **54,9** | **34,7** | **63,1** | **0,31** | **0,17** |
| HandMDM | 20 | 27,2 | 41,3 | 54,9 | 35,3 | 62,6 | 0,31 | 0,22 |
| corrigé | 1 | 16,2 | 26,7 | 41,9 | 15,0 | 43,2 | 0,29 | 0,34 |
| corrigé | 5 | 27,0 | 42,3 | 62,0 | 33,0 | 63,1 | 0,24 | 0,37 |
| corrigé | 10 | 29,3 | 44,0 | 63,2 | 35,1 | 63,6 | 0,24 | 0,44 |
| **corrigé** | **15** | **29,8** | **43,9** | **62,8** | **35,7** | **63,6** | **0,25** | **0,51** |
| corrigé | 20 | 29,0 | 43,6 | 62,3 | 36,3 | 62,7 | 0,26 | 0,57 |
| vrais mouvements | | | | | 61,7 | 93,0 | 0,03 | 1 |

- **Le modèle du papier génère des mouvements trop lents** : `speed` 0,17 à sa guidance 15, et 0,04 à guidance 1, où ils sont presque figés. THMR ne le montre pas. En vitesses physiques sur le test, à guidance 15 : poignets 2 fois trop lents, doigts 4 fois (tableau plus bas).
- **La correction aide aussi ce modèle** : à guidance 15, 3 fois plus de mouvement d'une frame à l'autre (0,51), FID 0,31 → 0,25, m2m R@10 +7,9 points ; m2m R@1 +2,0 et m2t R@1 +1,1, proches de l'incertitude (≈ 1 point).
- **Guidance 15 pour les deux bruits** : 10, 15 et 20 sont à égalité avec le bruit corrigé, et 15 est le réglage du papier. Sur le test, seul le bruit change donc.
- **Limite** : cette val (all − train) est notre reconstruction, les auteurs n'en ont pas publié. THMR y retrouve bien mieux les vrais mouvements (61,7) que sur `test_seen` (24,9) : lui et HandMDM ont probablement vu ces clips à l'entraînement (leur config pointe vers un autre dossier d'annotations). Suffisant pour choisir une guidance, pas pour annoncer un score. Nos modèles (c1, c3, juge) n'ont pas vu ces clips.

**Test** (guidance 15, 5 seeds 1234–1238, moyenne ± écart-type, jobs 1177451 et 1177453 ; la ligne « HandMDM » reprend les mouvements du Table 2) :

| Split | Bruit | m2m R@1 | m2m R@3 | m2m R@10 | m2t R@1 | m2t R@3 | m2t R@10 | FID | `speed` |
|---|---|---|---|---|---|---|---|---|---|
| seen (722) | HandMDM | 22,27 ± 1,11 | 35,07 ± 0,47 | 52,30 ± 0,75 | 52,66 ± 0,53 | 70,61 ± 0,90 | 83,74 ± 0,69 | 0,16 | 0,21 |
| seen (722) | corrigé | 21,02 ± 0,59 | 35,73 ± 0,82 | 54,16 ± 1,00 | **55,10 ± 0,27** | **73,74 ± 0,55** | **85,73 ± 0,37** | **0,14** | **0,56** |
| unseen (87) | HandMDM | 20,92 ± 3,59 | 40,23 ± 1,26 | 60,00 ± 2,85 | 28,97 ± 3,80 | 55,17 ± 1,92 | 74,02 ± 1,17 | 0,40 | 0,15 |
| unseen (87) | corrigé | 22,53 ± 1,17 | 40,69 ± 2,37 | 58,39 ± 0,86 | 28,97 ± 1,13 | 56,32 ± 1,63 | 76,78 ± 2,66 | 0,40 | **0,48** |

- **Ce qui change nettement : le mouvement d'une frame à l'autre**, environ 3 fois plus grand (0,21 → 0,56 et 0,15 → 0,48), encore deux fois trop faible. `speed` est notre mesure, pas celle du papier. Elle compterait aussi un tremblement comme du mouvement : exclu par les mesures ci-dessous.
- **Sur seen, léger gain** en m2t (+2,4 points de R@1) et en FID (0,16 → 0,14). **Pas de gain sur les métriques du Table 2** (m2m R@1 et R@3) : écarts de l'ordre de la variation entre seeds. Sur unseen, aucune différence mesurable (87 clips).
- **Lecture** : ces métriques voient peu qu'un mouvement est trop lent. C'est l'intérêt de donner aussi une mesure de mouvement.
- **m2t des générés au-dessus des vrais** (seen : 55,1 contre 24,9), avec THMR et sur le test nettoyé : ce n'est donc propre ni à notre juge, ni à notre val. Interprétation probable : le modèle génère le geste typique du texte, plus facile à reconnaître qu'un vrai signe pris dans une phrase. Un m2t au-dessus des vrais mouvements ne veut pas dire « meilleur que la réalité ».

**Mesures physiques et GIFs du HandMDM officiel** (22/12, `test_seen`, 722 clips, seed 1234, guidance 15, `handmdm_visualize.py` ; GIFs dans `logs/gifs_officiel`) :

| Généré / réel | Vitesse poignets | Accél. poignets | Vitesse doigts | Accél. doigts | Mains trop écartées au départ (réel : 5 %) |
|---|---|---|---|---|---|
| bruit corrigé | 0,84 | 0,93 | 0,54 | 0,51 | 7 % |
| bruit d'origine (papier) | 0,45 | 0,33 | 0,23 | 0,16 | 6 % |

- **Pas de tremblement avec le bruit corrigé** : aucune accélération ne dépasse le réel. Poignets presque à la bonne vitesse, **doigts deux fois trop lents**, comme c2 (0,58) et c1 (0,43–0,48) : ce défaut ne vient donc pas de notre format 198D.
- **Effet de la correction** : poignets de 20 à 38 cm/s (réel : 45), doigts de 43 à 99 deg/s (réel : 184), soit environ 2 fois plus vite. Le modèle du papier est trop lent, pas figé : sur les GIFs, ses mains se déplacent nettement (16769, 26223, 30080).
- **Pour le rapport, citer ces vitesses physiques plutôt que `speed`** (médiane sur 274 valeurs, surtout des doigts), qui donne un gain de 3 fois et décrit mal les poignets.
- **Réussites** (regardées aux frames de début, milieu et fin) : 16769 (les mains s'écartent, paumes vers le haut), 26223 (mains fermées qui s'ouvrent en s'écartant), 29811 (index sorti du poing). Les deux bruits donnent des poses très proches ; le corrigé bouge un peu plus.
- **Échecs**, presque toujours les mêmes avec les deux bruits : mauvaise forme de main ou mauvaise distance (18778 : « poings proches », main gauche ouverte et mains éloignées) ; contact avec le visage ignoré (40767 : la main ne monte pas au nez) ; mains qui se traversent et ne bougent pas (37443). La correction ne règle pas ces erreurs de sens.
- **Limite du juge** : sur 34349 et 38910, le vrai mouvement est lui aussi très mal classé (rangs 178 et 312).

**Résultat (c2) sur la val HandX, bruit d'origine de HandMDM** — 21/12, 2 048 clips, c2 époque 299, juge HandX époque 74, seed 1234 :

| Guidance | m2t R@1 | m2t R@3 | m2t R@10 | m2m R@1 | m2m R@10 | FID |
|---|---|---|---|---|---|---|
| 1 | 1,9 | 4,2 | 9,7 | 1,2 | 8,1 | 0,75 |
| 2,5 | 12,1 | 22,1 | 37,7 | 6,9 | 25,8 | 0,33 |
| 5 | 19,4 | 34,3 | 52,9 | 10,4 | 34,4 | 0,20 |
| **10 (meilleure)** | **21,4** | **36,2** | **56,0** | **10,9** | **34,9** | **0,16** |
| 15 (HandMDM) | 17,0 | 31,4 | 50,6 | 7,6 | 30,4 | 0,18 |
| vrais mouvements | 67,5 | 83,2 | 94,4 | | | 0,026 (deux moitiés) |
| hasard | 0,05 | | 0,49 | 0,05 | 0,49 | |

- **Guidance 10 avec ce bruit** (5 avec le bruit corrigé, plus bas) : meilleure en m2t et en FID, à égalité avec 5 en m2m. L'écart avec 5 est modeste (2 points de R@1, incertitude d'environ 1 point par score), celui avec 15 est net.
- c2 atteint 32 % du R@1 des vrais mouvements et 59 % de leur R@10.
- Même protocole pour c1 et c3 : guidance choisie sur la val de chaque dataset, puis test.
- Le FID est le plus mauvais à guidance 1 : voir le bruit du sampler ci-dessous.

**Ce que montrent les mouvements de c2** (200 clips de val, moyenne générée / moyenne réelle ; 1 = comme les vrais) :

| Guidance | 1 | 2,5 | 5 | 10 | 15 |
|---|---|---|---|---|---|
| Vitesse des poignets | 0,33 | 0,82 | 1,59 | 3,00 | 4,36 |
| Vitesse des doigts | 0,13 | 0,22 | 0,34 | 0,57 | 0,80 |
| Écart entre les poignets, frame 1 (réel : 25 cm) | 0,83 | 1,05 | 1,24 | 1,29 | 1,24 |
| Clips démarrant à plus de 42 cm d'écart (réel : 5 %) | 3 % | 10 % | 22 % | 26 % | 22 % |

- **Mains trop écartées au départ dans un quart des clips à guidance 10**, contre 5 % pour les vrais. C'est lié à la guidance (3 % à guidance 1), et repasser à 5 n'y change presque rien.
- **À guidance 1, les mains sont presque figées**, alors qu'un modèle de diffusion bien échantillonné devrait y retrouver les vitesses réelles. Aucune guidance ne convient : quand les doigts se rapprochent du réel, les poignets partent beaucoup trop loin (visible sur les GIFs, parfois dès la frame 1).
- **Cause principale : le bruit du sampler de HandMDM** (§5.2 ; confirmé sur c2, tableau suivant). À chaque pas, il ajoute un bruit de taille *variance* au lieu de sa racine (ex. pas 50 : 0,031 au lieu de 0,175). Vérifié sur un cas dont la réponse est connue (données gaussiennes, débruiteur optimal) : le sampler d'origine ne restitue que 6 à 21 % de l'écart-type réel, avec la racine 87 à 98 %. Trop peu de bruit ramène vers le mouvement moyen, et une guidance forte compense en exagérant.
- **Pourquoi les poignets surtout** (hypothèse) : HandMDM ne prédit que des rotations (§3), renormalisées au décodage ; nos 198D ajoutent des positions en mètres, que rien ne borne.

**Bruit corrigé (`--noise std`) sur c2** — 22/12, job 1175821, mêmes clips, même juge, même seed, sans réentraîner. Les quatre dernières colonnes portent sur 200 clips (généré / réel, sauf la dernière) :

| Guidance | m2t R@1 | m2t R@10 | m2m R@1 | FID | Vitesse poignets | Vitesse doigts | Écart frame 1 | Départ à plus de 42 cm |
|---|---|---|---|---|---|---|---|---|
| 1 | 5,2 | 22,2 | 3,1 | 0,16 | 0,67 | 0,46 | 0,97 | 6 % |
| 2 | 16,0 | 46,0 | 8,5 | 0,12 | 0,84 | 0,49 | 1,03 | 10 % |
| 3 | 21,3 | 55,1 | 10,8 | 0,12 | 1,04 | 0,52 | 1,09 | 16 % |
| **5 (retenue)** | **25,0** | **61,2** | **12,0** | **0,13** | 1,44 | 0,58 | 1,15 | 15 % |
| 7,5 | 24,7 | 62,3 | 11,9 | 0,14 | 1,94 | 0,68 | 1,20 | 19 % |
| 10 | 24,5 | 60,3 | 11,5 | 0,15 | 2,55 | 0,78 | 1,21 | 20 % |
| *bruit HandMDM, guidance 10* | *21,4* | *56,0* | *10,9* | *0,16* | *3,00* | *0,57* | *1,29* | *26 %* |

- **La correction améliore c2** : à la meilleure guidance de chaque version, +3,6 points de R@1 et +5,2 de R@10 en m2t, FID 0,16 → 0,13, et des poignets bien moins exagérés (3,00 → 1,44). À guidance 1, le FID passe de 0,75 à 0,16 : le manque de bruit expliquait bien l'essentiel du figement.
- **Guidance 5 retenue** : 5, 7,5 et 10 sont à égalité pour le juge (écarts d'environ 1 point, l'incertitude) ; on prend celle qui exagère le moins. À guidance 3, les poignets ont la bonne vitesse, mais le R@1 perd 3,7 points.
- **Ce qui reste** : les doigts vont environ deux fois moins vite que les vrais, même à guidance 1 (0,46), et 15 % des clips démarrent encore trop écartés. Le bruit n'explique donc pas tout ; cause non identifiée (modèle trop lisse, ou tremblements dans les vraies données).
- c2 atteint 37 % du R@1 des vrais mouvements et 65 % de leur R@10.
- **Pour c1, c2 et c3 : `--noise std` partout**, guidance rechoisie sur la val de chaque dataset. Le Table 2 (a) garde le bruit d'origine ; HandMDM officiel avec bruit corrigé : (a bis).

**Résultat (c2) sur le test HandX** (9 648 clips, juge époque 74, moyenne ± écart-type sur les seeds 1234–1236, guidance choisie sur la val) :

| Bruit, guidance | m2t R@1 | m2t R@3 | m2t R@10 | m2m R@1 | m2m R@10 | FID | Vitesse poignets / doigts | Départ trop écarté |
|---|---|---|---|---|---|---|---|---|
| HandMDM, 10 (job 1175744) | 10,28 ± 0,20 | 19,77 ± 0,39 | 33,48 ± 0,25 | 4,26 ± 0,13 | 17,59 ± 0,10 | 0,17 | 2,8 / 0,6 | 19 % |
| **corrigé, 5** (job 1177100) | **12,52 ± 0,15** | **22,78 ± 0,12** | **37,64 ± 0,18** | **5,19 ± 0,11** | **20,82 ± 0,21** | **0,13** | 1,4 / 0,6 | 16 % |
| vrais mouvements | 47,5 | 67,1 | 83,0 | | | 0,006 (deux moitiés) | 1 / 1 | 5 % |
| hasard | 0,01 | | 0,10 | 0,01 | 0,10 | | | |

- Scores plus bas que sur la val, en partie parce que le test a 4,7 fois plus de textes à départager : on compare les modèles entre eux sur le même test, jamais val contre test. Le FID, lui, ne bouge presque pas (0,16 → 0,17).
- **Pas de tremblement** : accélération généré / réel de 0,82 (poignets) et 0,40 (doigts), sous les rapports de vitesse (1,4 et 0,6).
- **La correction du bruit est confirmée sur le test** : +2,2 points de R@1 et +4,2 de R@10 en m2t, FID 0,17 → 0,13, pour un écart entre seeds d'environ 0,2 point. Chiffre retenu pour c2 : la ligne « corrigé ».

**GIFs de c2 sur la val, avant / après** (12 clips au hasard, les mêmes ; `logs/gifs_c2`, `logs/gifs_c2_std`, regardés aux frames 1 et 31, et 60 pour les deux premiers) :
- **Corrigés** : `00036311` (main gauche 50 cm trop haut dès la frame 1, maintenant à côté de l'autre) ; `00003004` (main gauche qui reculait de plusieurs dizaines de cm, maintenant en place).
- **Échec restant** : `00045736`, mains à plus de 50 cm l'une de l'autre dès la frame 1 alors que les vraies se touchent presque, et la gauche s'éloigne encore.
- **Autre défaut, avec les deux bruits** : mains qui se traversent (`00046245`, `00046077`). Rien dans la perte ne l'interdit, et le juge ne le mesure pas.
- **Texte ambigu** : « far apart » décrit souvent des mains à 10–20 cm. Le texte ne fixe donc pas l'écart, et la guidance pourrait l'exagérer (hypothèse).

**(b) HandMDM officiel sur HandX, sans réentraînement** (zero-shot ; val, contrôle et test faits ; vérification de l'origine des clips à lancer) : il n'a appris que la langue des signes, on lui donne les textes de HandX. Même protocole que c2 : juge HandX époque 74, bruit corrigé, guidance choisie sur la val (1 / 2,5 / 5 / 10 / 15), puis un passage sur le test (3 seeds). À comparer à c2 (référence entraînée sur HandX) et au hasard.
- **Ce qui le pénalise en plus du domaine**, à signaler dans le rapport : son texte est coupé à 77 tokens (90,6 % des textes HandX, l'interaction est presque toujours perdue), et les clips durent 2 s contre 0,5 s en médiane à l'entraînement.
- **c1 sur HandX**, même texte coupé mais entraîné directement en 198D, aidera à séparer l'effet de la conversion de celui du domaine.

Val HandX (22/12, 2 048 clips, P100, seed 1234 ; vitesses : généré / réel, sur 200 clips) :

| Modèle, guidance | m2t R@1 | m2t R@10 | m2m R@1 | m2m R@10 | FID | Vitesse poignets / doigts | Départ trop écarté |
|---|---|---|---|---|---|---|---|
| officiel, 1 | 0,00 | 0,39 | 0,00 | 0,34 | 0,78 | 1,12 / 0,48 | 0 % |
| officiel, 2,5 | 0,00 | 0,88 | 0,05 | 1,03 | 0,72 | 1,20 / 0,61 | 0 % |
| **officiel, 5 (retenue)** | **0,10** | **0,98** | **0,10** | **1,17** | **0,66** | 1,46 / 0,81 | 0 % |
| officiel, 10 | 0,00 | 0,88 | 0,10 | 0,73 | 0,59 | 1,89 / 1,13 | 2 % |
| officiel, 15 | 0,05 | 0,98 | 0,05 | 0,93 | 0,56 | 2,18 / 1,33 | 4 % |
| *c2 (entraîné sur HandX), 5* | *25,0* | *61,2* | *12,0* | *41,0* | *0,13* | *1,44 / 0,58* | *15 %* |
| vrais mouvements | 67,5 | 94,4 | | | 0,026 | 1 / 1 | 5 % |
| hasard | 0,05 | 0,49 | 0,05 | 0,49 | | | |

- **Pratiquement au hasard** : à guidance 5, 20 clips sur 2 048 ont le bon texte dans les 10 premiers (10 attendus par hasard, 1 253 pour c2). C'est un peu plus que le hasard (p ≈ 0,003), mais sans intérêt pratique. Les mains bougent et partent à la bonne distance : elles ne sont ni figées ni absurdes, elles ne suivent pas le texte.
- **Guidance 5** : aucune ne se détache ; 5 et 15 ont le meilleur m2t R@10, et 5 exagère moins les vitesses.
- **Contrôle réussi (22/12)** : un bug de conversion donnerait aussi le hasard, donc on a passé le même modèle dans le même script et la même conversion sur `test_seen` de BOBSL3DT, qu'il connaît (juge BOBSL3DT, bruit corrigé, guidance 15, 3 seeds). Critère fixé avant : m2t R@10 > 40. Résultat : **84,2**.

  | Officiel sur `test_seen` (722 clips) | m2t R@1 | m2t R@3 | m2t R@10 | m2m R@1 | m2m R@10 | FID | Vitesse poignets / doigts |
  |---|---|---|---|---|---|---|---|
  | converti en 198D, notre juge | 48,38 ± 0,46 | 70,27 ± 0,47 | 84,21 ± 1,19 | 20,55 ± 1,11 | 53,42 ± 0,73 | 0,17 | 0,88 / 0,54 |
  | 274D, THMR (a bis) | 55,10 ± 0,27 | 73,74 ± 0,55 | 85,73 ± 0,37 | 21,02 ± 0,59 | 54,16 ± 1,00 | 0,14 | 0,84 / 0,54 |
  | vrais mouvements, notre juge | 19,5 | 34,5 | 56,9 | | | 0,10 (deux moitiés) | 1 / 1 |

  La génération et la chaîne sont bonnes, et notre juge 198D classe presque comme THMR. Cette ligne sert aussi de référence pour c1 et c3 sur BOBSL3DT.
- **Test HandX (23/12, 9 648 clips, guidance 5, 3 seeds, P100)** : au hasard, comme sur la val.

  | Modèle | m2t R@1 | m2t R@3 | m2t R@10 | m2m R@1 | m2m R@10 | FID | Vitesse poignets / doigts |
  |---|---|---|---|---|---|---|---|
  | officiel (zero-shot) | 0,01 ± 0,01 | 0,04 ± 0,02 | **0,16 ± 0,03** | 0,02 ± 0,00 | 0,18 ± 0,01 | 0,65 | 1,6 / 0,8 |
  | *c2 (entraîné sur HandX, 3090)* | *12,52* | *22,78* | ***37,64*** | *5,19* | *20,82* | *0,13* | *1,4 / 0,6* |
  | vrais mouvements | 47,5 | 67,1 | 83,0 | | | 0,006 (deux moitiés) | 1 / 1 |
  | hasard | 0,01 | | 0,10 | | | | |

- **Ce que le contrôle ne voit pas : l'origine des clips.** Nos sorties ont l'origine au milieu des poignets, HandX l'a sur le poignet droit (§3) : le juge HandX n'a jamais vu notre placement. Sur BOBSL3DT, réel et généré ont la même convention, donc le contrôle ne peut pas le détecter. **Tant que ce n'est pas mesuré, écrire « au hasard selon notre juge »**, pas « ne suit pas du tout le texte ».
- **Vérification** (`handmdm_check_placement.py`, CPU, rien n'est régénéré) : les 200 clips val déjà enregistrés, réels et générés, notés avec les deux origines. **Critère fixé avant** : si les générés replacés comme HandX dépassent 5 % en m2t R@10 (10 clips sur 200, hasard ≈ 1), le placement explique une partie de l'échec ; sinon, non. Les réels mis à notre origine disent combien le juge perd à cause du seul placement. Dans les deux cas, le prochain passage sur le test utilisera l'origine de HandX.
- **GIFs (12 clips val, les mêmes que c2)** : mains souvent dressées et levées, comme en langue des signes. Le début du texte (main gauche, la partie que CLIP lit) semble parfois suivi : pince pouce-index gauche demandée et visible sur `00046245` (rang 153 / 2 048) et en partie sur `00046077` (rang 613). Non suivi ailleurs : main gauche « immobile » qui bouge (`00052032`), mains « éloignées » qui se touchent (`00045736`). Trop peu de clips pour conclure.
- **Autres causes possibles, non séparées** : texte coupé, durée (2 s), juge HandX peu à l'aise avec un style signé.

**Analyse des échecs en (b) :** on regarde les résultats selon le type de texte. Hypothèses à tester :
- interactions entre les deux mains ;
- grandes translations ;
- séquences longues ;
- vocabulaire non signé.

**(c1) HandMDM entraîné en 198D sur BOBSL3DT, test `test_seen`** (24/12, 722 clips, juge BOBSL3DT, bruit corrigé, 3 seeds, P100 ; guidance choisie pour chacun) :

| Modèle | m2t R@1 | m2t R@3 | m2t R@10 | m2m R@1 | m2m R@3 | m2m R@10 | FID | Vitesse poignets / doigts | Départ trop écarté |
|---|---|---|---|---|---|---|---|---|---|
| **c1**, époque 299, guidance 10 | 48,66 ± 0,68 | 70,96 ± 0,47 | 85,55 ± 0,23 | 23,36 ± 0,54 | 36,15 ± 1,18 | 53,32 ± 0,85 | 0,16 | 0,99 / 0,49 | 10 % |
| officiel converti, guidance 15 | 48,38 ± 0,46 | 70,27 ± 0,47 | 84,21 ± 1,19 | 20,55 ± 1,11 | 34,53 ± 0,91 | 53,42 ± 0,73 | 0,17 | 0,88 / 0,54 | 11 % |
| vrais mouvements | 19,5 | 34,5 | 56,9 | | | | 0,10 (deux moitiés) | 1 / 1 | 5 % |

- **c1 fait jeu égal avec l'officiel** : + 0,3 point en m2t R@1 et + 1,3 en R@10, bien en dessous des seuils fixés avant (8 et 3 points, §5.6). Se limiter aux deux mains en 198D ne coûte rien de mesurable, et notre entraînement est validé : c1 est une bonne référence pour c3.
- **Limite** : le juge ne voit que les mains. Il ne dit rien de ce que l'officiel fait en plus (bras, buste).
- **Doigts toujours deux fois trop lents**, comme l'officiel et c2.
- **GIFs de c1** (5 réussites et 5 échecs selon le juge, parmi 200 clips ; `gifs_seed1234/`) :
  - vraies réussites : `28021` (index et majeur tendus, mains immobiles : très proche du réel), `23863` (poings symétriques, un doigt tendu) ;
  - **bonne pose, mais presque sans mouvement**, pourtant au rang 1 : `24277` (la main doit se fermer), `38551` (elle doit avancer et tourner). Le juge récompense surtout la forme de la main, il voit mal un mouvement manquant ;
  - vrais échecs : `16501` (bonne forme, mais mains croisées), `37443` (mouvement alterné absent, raté aussi par l'officiel), `38714` (texte long, deux mains, elles se traversent), `36275` (« touche le menton » : le visage n'existe pas en 198D) ;
  - échec discutable : `20536` (rang 86), la main droite est bien au poignet gauche, comme demandé.
  - Pour le rapport : `28021` et `23863` (réussites), `38551` (limite du juge), `16501` et `37443` (échecs).

**Lecture de (c3) :**
- s'il est meilleur sur les deux tests, les données sont complémentaires ;
- s'il est meilleur sur HandX mais moins bon sur BOBSL, les deux domaines se font concurrence ;
- s'il n'y a pas de gain, l'écart de domaine est trop grand.

**Visualisations (étape 9, obligatoire) :** animations 3D vérité terrain / génération côte à côte, sur des exemples réussis et ratés de chaque expérience.

---

## 8. Plan de travail

| Étape | Contenu | Dépend de | État |
|---|---|---|---|
| 0 | Port HandMDM (denoiser, diffusion, CLIP) | — | ✅ fait |
| 1 | Script d'inférence avec le checkpoint officiel (porté de `inference.py`) | checkpoint | ✅ fait : sorties `[N, 15, 274]` sans NaN, différentes selon le texte |
| 2 | Loader BOBSL3DT (LMDB + annotations), en 274D : `data/bobsl3dt_loader.py` | données BOBSL3DT | ✅ fait, validé par l'étape 3 sur les vraies données |
| 3 | Reproduction du Table 2 (a) : THMR + métriques porté dans `models/thmr/` + script `handmdm_eval.py` | 1, 2, checkpoint THMR | ✅ reproduit (5 seeds, §7) |
| 4 | Conversion SMPL-X 274D → 198D + visualisation | fichiers du modèle SMPL-X | ✅ écrite et vérifiée (13 mm, §3) ; GIFs à regarder |
| 5 | Embeddings CLIP des textes HandX (et de `""`) | LMDB HandX | ✅ calculés (`datasets/handx_clip/`) ; HandX en 3 tokens (§4) |
| 6 | Évaluateur commun 198D (port de TMR, entraîné sur BOBSL3DT + HandX) | 2, 4, 5 | en cours : BOBSL3DT converti (§3) ; entraînement TMR porté, test de vitesse fait (§6.5) ; test HandX au hasard expliqué et corrigé (filtre MPNet, §6.5) ; **juge HandX entraîné** (`epoch=74`, test R@1 45,7 / R@10 81,8 avec `last`) ; **juge BOBSL3DT entraîné** (`last`, `test_seen` R@1 19,5 / R@10 56,9 ; THMR 24,9 / 63,2) ; commun facultatif |
| 7 | Zero-shot sur HandX (b) + analyse des échecs | 1, 4, 6 | en cours : évaluation écrite (`handmdm_eval198.py`, §6.6) et contrôlée sur BOBSL3DT ; **HandX au niveau du hasard** (test : m2t R@10 0,16 contre 37,6 pour c2) ; GIFs regardés ; à faire : mesurer l'effet de l'origine des clips sur le juge (script prêt), puis reformulation des textes par Qwen (facultatif, §4), puis analyse des échecs |
| 8 | Trainer HandMDM + entraînements (c1–c4) | 2, 4, 5 | en cours : trainer écrit et testé (`handmdm_train.py`, §5.6) ; **c2 terminé** (300 ép., ≈ 6 h, pas de surapprentissage) ; **c1 terminé et testé** (`test_seen` : m2t R@1 48,7 / R@10 85,6, à égalité avec l'officiel converti, 48,4 / 84,2) ; **c3 en cours jusqu'à 300 époques** (§5.6) ; **bruit corrigé validé sur la val** (`--noise std`, guidance 5, §7)  ; **c2 testé** (m2t R@1 12,5, FID 0,13) ; GIFs de c1 regardés (§7) ; à faire : tester c3 ; c4 inutile tant que c1 et c3 tiennent dans le temps |
| 9 | Option : textes BOBSL3DT découpés en 3 champs | 8 | si le temps le permet |

Priorité donnée par Léore : faire **proprement les axes 1 et 2** avant l'axe 3.

**Où tout se trouve (cluster Télécom) :** les données sont dans `/home/infres/yrothlin-24/HandFlow/datasets/` (chez Yanic).
Chacun pointe dessus depuis son clone avec des liens symboliques (`datasets/HandMDM/annotations`, `datasets/HandMDM/motions/lmdb--bobsl3dt`, `HandX`, `mano_v1_2`, `preprocessed`).
Les checkpoints sont dans `checkpoints/handmdm/` et `checkpoints/thmr/`.
Environnement : `module load python/3.10.12 && source ~/.venvs/handflow/bin/activate`.
Le Python du module cherche `libbz2.so.1.0`, absent des nœuds sous ce nom : un lien dans `~/.venvs/handflow/extra_lib` (ajouté au `LD_LIBRARY_PATH` par `activate`) corrige l'import de `clip`.
Calcul : jamais sur `gpu-gw`. Petits tests sur la partition `CPU` (`srun -p CPU … --pty bash`, avec `--device cpu`). GPU sur la partition `3090` : notre PyTorch (CUDA 13.0) ne supporte plus les P100. Pour les **évaluations**, `jobs/setup_torch_p100.sh` installe à part la même version compilée pour CUDA 12.6 (sur scratch, l'environnement habituel n'est pas modifié) ; les jobs d'évaluation la prennent tout seuls sur une P100. Contrôle (c2, val HandX, bruit corrigé, guidance 5, job 1177374) : juge identique (référence 67,53 / 94,38), m2t 25,1 / 61,8 et FID 0,13 contre 25,0 / 61,2 et 0,13 sur 3090, soit un écart comme entre deux seeds ; génération 2,3 fois plus lente. Ne pas comparer finement un score P100 à un score 3090. Les entraînements restent sur 3090.

---

## 9. Code de l'axe 1 : ce qui est copié, adapté ou écrit

Sources : [HandMDM](https://github.com/leorebensabath/HandMDM) (THMR est dans son dossier `TMR/`), [TMR](https://github.com/Mathux/TMR) (script et configs d'entraînement, absents de HandMDM), et [OpenAI CLIP](https://github.com/openai/CLIP) pour le paquet `clip`.
**Copie** = code identique. **Copie + modif.** = même calcul, interface ou dépendances changées. **Écrit** = nouveau code.
Le détail de chaque adaptation est dans l'en-tête du fichier.

| Fichier | Source (HandMDM) | Statut | Ce qui change |
|---|---|---|---|
| `models/handmdm/denoiser.py` | `src/model/mdm_smpl.py` | Copie | — |
| `models/handmdm/positional_encoding.py` | `src/model/positional_encoding.py` | Copie | — |
| `models/handmdm/schedule.py` | `src/model/schedule/cosine.py` | Copie | — |
| `models/handmdm/constants.py` | `src/model/constants.py` | Copie | — |
| `models/handmdm/normalizer.py` | `src/normalizer.py` | Copie + modif. | accepte les stats en tenseurs (HandX) ; `save()` retiré |
| `models/handmdm/diffusion.py` | `src/model/diffusion_base.py`, `gaussian.py` | Copie + modif. | sans Lightning ni STMC, code mort retiré |
| `models/handmdm/text_encoder.py` | `src/model/text_encoder.py`, `src/data/text.py` | Copie + écrit | `CLIP_wrapper` copié ; `to_tx_dict` écrit |
| `handmdm_inference.py` | `inference.py` | Copie + modif. | sans Hydra, plusieurs textes par lot, sortie `.npz`, pas de rendu |
| `data/bobsl3dt_loader.py` | `src/data/{lmdb_utils, motion_lmdb, text, text_motion, collate}.py` | Copie + modif. | chemins en arguments, CLIP à la volée si un embedding manque |
| `models/thmr/actor.py` | `TMR/src/model/actor.py` | Copie | encodeurs + décodeur |
| `models/thmr/text_encoder.py` | `TMR/src/model/text_encoder.py` | Copie + modif. | sans cache codé en dur ; troncature à 512 tokens (textes HandX longs) |
| `models/thmr/tmr.py` | `TMR/src/model/{tmr, temos}.py`, `TMR/src/load.py` | Copie + modif. | sans Lightning (TMR et TEMOS fusionnés, pertes identiques) ; décodeur optionnel ; `load_thmr` réécrit (sans Hydra ni découpage du checkpoint) |
| `models/thmr/metrics.py` | `TMR/src/model/metrics.py` | Copie + modif. | fonctions utiles seulement (dont `all_contrastive_metrics` pour la validation), code de débogage retiré |
| `models/thmr/losses.py` | `TMR/src/model/losses.py` | Copie | `__repr__` corrigé (attribut inexistant) |
| `handmdm_train.py` | `train.py` + `configs/` ; `training_step`, `validation_step`, `configure_optimizers` de `src/model/gaussian.py` | Copie + modif. | boucle PyTorch simple ; 198D, BOBSL3DT et / ou HandX ; batches d'un seul dataset ; stats calculées au départ ; val par dataset à bruit fixe ; `--bobsl-train-size` (c4) |
| `data/generation_dataset.py` | `TextMotionDataset.load_keyid` (`src/data/text_motion.py`), `prepare/text_stats.py` | Copie + modif. | 198D via les datasets de l'évaluateur ; HandX en 3 tokens CLIP, ou texte fusionné en un token (`merged`, modèles entraînés sur BOBSL3DT seul) ; stats texte calculées au départ |
| `jobs/handmdm_train.sbatch` | — | Écrit | entraînement HandMDM 198D (3090, 48 Go, 36 h, reprise avec `--resume`) ; logs dans `logs/handmdm_train/` |
| `handmdm_eval.py` | `eval.py` | Copie + modif. | sans Hydra ; ajoute `gt_m2t`, `gt_FID_halves`, `speed`, `--noise std` et la val ; sans scores de fluidité ni rendu |
| `handmdm_eval198.py` | `eval.py` (`compute_features`), via `handmdm_eval.py` | Copie + modif. | datasets et juges 198D ; stats du juge ; `""` complété à 3 tokens ; plusieurs checkpoints, guidances et seeds ; refuse les comparaisons fausses ; HandMDM officiel : sorties 274D converties en 198D ; rangs de tous les clips sauvés ; métriques réutilisées telles quelles |
| `handmdm_visualize.py` | `animate_panels` : `Mano3DPlot.animate_feature_comparison` (`data/3d_mano_plot.py`, Yanic) | Écrit, sauf `animate_panels` : copie + modif. (nombre de panneaux libre au lieu de 2) | GIFs du HandMDM officiel : réel / papier / bruit corrigé ; réutilise `compute_features`, `text_ranks`, `print_stats` et la conversion 274D → 198D |
| `handmdm_visualize198.py` | rendu : `Mano3DPlot` (`data/3d_mano_plot.py`, Yanic) | Écrit | GIFs réel / généré avec le texte ; affiche les mesures de `data/motion_stats.py` |
| `jobs/setup_torch_p100.sh` | — | Écrit | installe PyTorch pour les P100, à côté de l'environnement habituel |
| `data/check_bobsl_overlap.py` | — | Écrit | fuite de données : clips de val / test BOBSL3DT déjà présents dans le train (même extrait, chevauchement) |
| `data/motion_stats.py` | — | Écrit | vitesses, accélérations et position de départ des mains en 198D |
| `jobs/handmdm_visualize.sbatch` | — | Écrit | GIFs du HandMDM officiel, partition CPU |
| `handmdm_check_placement.py`, `jobs/handmdm_check_placement.sbatch` | juge, textes et rangs : `handmdm_eval198.py` | Écrit | effet de l'origine des clips sur le juge HandX (CPU) |
| `jobs/handmdm_visualize198.sbatch` | — | Écrit | le même sur la partition CPU ; logs dans `logs/handmdm_eval/` |
| `jobs/handmdm_eval198.sbatch` | — | Écrit | évaluation 198D (3090, 32 Go, 1 h) ; logs dans `logs/handmdm_eval/` |
| `data/check_bobsl3dt.py` | — | Écrit | vérifie qu'un split est complet : ids annotés, frames lues = attendues, fichiers présents |
| `data/check_handx_conventions.py` | — | Écrit | mesure les conventions des fichiers HandX bruts (main au repos, repère, unité) |
| `data/bobsl_to_handx.py` | `prepare/motion_feats_to_smpl.py` (décodage 274D) ; paquet `smplx` (cinématique) ; `data/mano.py` (6D, 198D) | Copie (décodage) + écrit | rotations globales des poignets, décalage de repère SMPL-X → MANO, repère canonique, translation MANO, 25 → 30 fps |
| `move_origin` dans `data/bobsl_to_handx.py` | règle de [HandX, `split_skeleton.py`](https://github.com/handx-project/HandX/blob/main/data/processing/ARCTIC/split_skeleton.py) | Écrit d'après la règle | translate tout le clip pour mettre l'origine sur le poignet droit ; en 198D au lieu des positions des joints ; retour possible à notre origine |
| `data/check_bobsl_to_handx.py` | — | Écrit | vérifie la conversion sur de vrais clips et sauve des GIFs |
| `data/handx_clip_embeddings.py` | `src/data/text.py` (`save_text_embeddings`) | Copie + modif. | textes lus dans notre LMDB HandX ; texte fusionné + 3 champs ; ordre trié ; statistiques de longueur en tokens |
| `jobs/handx_clip.sbatch` | — | Écrit | job SLURM de l'étape 5 (3090, 64 Go) ; logs dans `logs/handx_clip/` |
| `data/convert_bobsl3dt.py` | — | Écrit | conversion de tout BOBSL3DT en 198D par morceaux, fusion en un LMDB, splits (dont val), statistiques, relecture (`check`) |
| `jobs/convert_bobsl3dt.sbatch` | — | Écrit | job array de la conversion (32 morceaux, partition CPU) |
| `jobs/merge_bobsl3dt.sbatch` | — | Écrit | fusion des 32 morceaux, lancée automatiquement après le job array |
| `jobs/handmdm_eval.sbatch` | — | Écrit | job SLURM (partition 3090) ; logs dans `logs/handmdm_eval/` |
| `jobs/handmdm_eval_seeds.sbatch` | — | Écrit | même job sur 5 seeds (1234–1238) en parallèle (job array) |
| `handmdm_eval_aggregate.py` | — | Écrit | moyenne ± écart-type sur les seeds, à côté des chiffres du papier |
| `data/retrieval_dataset.py` | `TextMotionDataset` de [TMR](https://github.com/Mathux/TMR/blob/master/src/data/text_motion.py) (logique) | Écrit | datasets 198D BOBSL3DT et HandX pour l'évaluateur ; normalisation commune ; batches d'un seul dataset ; val HandX mise de côté ; seuils de filtrage par dataset |
| `tmr_train.py` | `train.py` + `configs/` de [TMR](https://github.com/Mathux/TMR) ; étapes Lightning de `TMR/src/model/tmr.py` | Copie + modif. | boucle PyTorch simple ; embeddings de texte calculés sur GPU ; un ou deux datasets (`--datasets`) ; validation par dataset ; filtrage des faux négatifs par dataset (THMR pour BOBSL3DT, aucun pour HandX) ; `--eval-test` (`gt_m2t`, FID entre moitiés) |
| `jobs/tmr_train.sbatch` | — | Écrit | entraînement de l'évaluateur (3090, 48 Go, 36 h, reprise avec `--resume`) ; logs dans `logs/tmr_train/` |
| `data/check_handx_splits.py` | — | Écrit | compare train et test HandX : alignement MANO ↔ positions (donc textes), features, textes |
| `data/check_text_similarity.py` | — | Écrit | similarités MPNet entre textes d'un dataset, comparées aux seuils de filtrage de TMR |

**Vérifications :** le port HandMDM (poids, perte, échantillons) et THMR (latents, similarités, R@k, FID) donnent des résultats **identiques** à l'original sur les mêmes entrées. Idem pour les pertes d'entraînement de TMR (`compute_loss`, écart 0,0 en train et en éval).

## 10. Points ouverts

- Fréquence d'échantillonnage de HandX, et méthode exacte de son repère canonique.
- Convention de signe des rotations dans `motion_feats_to_smpl.py`, et `flat_hand_mean` SMPL-X par rapport à MANO.
- Longueur des textes HandX fusionnés par rapport à la limite CLIP de 77 tokens.
- Écart entre CLIP en fp16 (GPU) et en fp32 (CPU) sur les embeddings.
- Longueur commune des séquences pour l'entraînement combiné (BOBSL3DT : médiane 16 frames à 30 fps, p95 32 ; HandX : 60 frames).
