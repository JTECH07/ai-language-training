# Pack Kaggle gratuit — Fine-tuning Whisper fon (GPU T4)

Entraînement complet (encodeur + décodeur) d'un Whisper sur le corpus JML-fon-speech-v1,
sur le **GPU gratuit de Kaggle** (T4 — quota hebdomadaire, session jusqu'à ~12 h).
Aucun paiement. Contenu :

| Fichier | Rôle |
|---|---|
| `train_whisper_fon.ipynb` | Notebook à lancer sur Kaggle (self-contained via clone du dépôt) |
| `prepare_jml.py` | Télécharge `transcribed.csv` (HF) + N premiers tar audio en streaming, génère les splits locuteur-disjoints (85/7/8) |
| `train_whisper_gpu.py` | Fine-tuning complet via Seq2SeqTrainer : lr 1e-5, warmup 5 %, cosine, checkpoint/epoch, WER dev |

## Pourquoi le GPU maintenant

La phase CPU (décodeur seul, whisper-tiny) a atteint son plafond documenté dans le README racine :
meilleur modèle **run 4, WER 0,875** (100 clips dev locuteur-disjoint). Tout entraînement plus long
ou en continuation dégrade la génération (boucles de répétition). Le fine-tuning complet avec
schedule propre est le levier suivant — il exige un GPU.

## Pas à pas (compte Kaggle gratuit)

1. Créer un compte sur [kaggle.com](https://www.kaggle.com) (gratuit).
2. **Vérifier son numéro de téléphone** dans les paramètres du compte — requis pour activer
   le GPU et l'accès Internet des notebooks.
3. Créer un notebook : **Create → New Notebook**, puis ouvrir les réglages (panneau de droite) :
   - **Accelerator : GPU T4 x1** (16 Go VRAM — suffisant pour whisper-small en batch 8 × accum. 4)
   - **Internet : ON** (indispensable pour télécharger le corpus et cloner le dépôt)
4. Importer notre notebook : menu **File → Import Notebook** (uploader `train_whisper_fon.ipynb`),
   ou coller les cellules à la main dans un notebook vierge.
5. **Run All**. Déroulement attendu :
   - vérification GPU + installation des dépendances (~2 min)
   - clone du dépôt GitHub public `JTECH07/ai-language-training`
   - `prepare_jml.py --num-tars 3` : téléchargement streaming des 3 premiers tar
     (~25 000 clips, ~6 Go extraits — le `.tar` n'est jamais stocké)
   - **smoke test** (`--max-clips 1000`, 1 epoch) : valide la chaîne en quelques minutes
   - **entraînement complet** whisper-small, 2 epochs (~1 h/epoch estimé sur T4 pour ce sous-ensemble)
6. **Récupération** : un checkpoint est sauvegardé à chaque epoch. Bouton **Save Version** →
   onglet **Output** → télécharger `out/whisper-fon-v1/final/` (ou un `checkpoint-*`).
   Le WER dev (500 clips locuteur-disjoint) est loggé à chaque epoch dans les outputs.

## Limites Kaggle à connaître

- **Disque de travail ~20 Go** : 3 tar extraits ≈ 6 Go + checkpoints whisper-small (~1 Go/epoch
  avec optimizer, `save_total_limit=3`). Au-delà de 3 tar, surveiller l'espace ou entraîner par
  tranches successives (reprendre depuis le dernier checkpoint).
- **Session ~12 h max, quota GPU hebdomadaire** : les checkpoints par epoch permettent de reprendre.
- **Internet OFF par défaut** sur les nouveaux notebooks : bien l'activer (étape 3), sinon
  le téléchargement HF et le clone GitHub échoueront.

## Dépannage

- **`torch.OutOfMemoryError: CUDA out of memory`** (crash observé au step 129, loss déjà à 0,66) :
  le Trainer activait les 2 T4 en DataParallel, dont la collecte des logits (vocabulaire 51 865)
  sature la VRAM du GPU 0. Correctif : **un seul GPU** (`CUDA_VISIBLE_DEVICES=0` dans la cellule),
  batch 4 × accumulation 8, `gradient_checkpointing=True`, et **1 epoch d'abord** (checkpoint sauvegardé).
- **« Your notebook tried to allocate more memory than available. It has restarted »** :
  bug corrigé le 31/12 — l'ancienne version pré-calculait tous les spectrogrammes en RAM
  (~19 Go pour 20 000 clips). La version actuelle charge l'audio **à la volée** (RAM constante).
  Après un redémarrage de session : les données téléchargées et le clone sont conservés dans
  `/kaggle/working` — relancer la cellule pip, `git pull` dans le dépôt, supprimer `out/smoke`
  (libère ~3,5 Go), puis lancer directement la cellule d'entraînement complet (ne pas retélécharger).
- **`git clone` fatal « already exists »** : sans conséquence si le dossier est déjà cloné —
  utiliser `git pull` pour récupérer les correctifs.

## Alternatives gratuites équivalentes

- **Google Colab** (GPU T4 gratuit, session ~12 h) : mêmes scripts, mêmes commandes —
  monter le notebook Colab avec le même contenu, `git clone` puis les deux scripts.
- **Hugging Face Spaces / ZeroGPU** : possible mais plus contraignant pour un entraînement long.

## Référence à battre

| Modèle | WER dev (locuteur-disjoint) |
|---|---|
| Whisper-tiny CPU décodeur-seul (run 4, notre champion CPU) | **0,875** (100 clips) |
| Whisper-small fine-tuné complet (ce pack) | cible : nettement < 0,875 sur 500 clips dev |
