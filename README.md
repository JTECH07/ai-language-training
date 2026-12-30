# ai-language-training — Entraînement des modèles de langue DOKUN (fon/gun)

Entraînements gratuits, en local (CPU), des modèles de **ƉƆKUN** (plateforme du patrimoine
vivant du Bénin) : ASR fon pour ƉƆKUN Voice/Bridge, à partir des corpus déjà téléchargés ici.

## Données (déjà présentes en local, non versionnées)

| Source | Contenu | Volume | Licence |
|---|---|---|---|
| **JML-fon-speech-v1** (`JaimeMaLangue/JML-fon-speech-v1`, HF) | Audio fon 16 kHz mono + transcriptions **tonales validées par des linguistes** | **127 574 clips transcrits (~269 h, 745 locuteurs)** + 86 243 clips non transcrits | CC BY 4.0 |
| Splits locuteur-disjoints (repo DOKUN `pitchlab_dokun`) | `storage/app/corpus/jml_splits/{train,dev,test}.jsonl` (train 103 781 / dev 9 679 / test 14 114) | métadonnées | — |
| LLM SFT v1 (repo DOKUN) | `llm_sft_v1.jsonl` FR↔fon + prononciation | 22 842 exemples ChatML | — |
| Glossaires (repo DOKUN) | Dictionnaire fon–fr + lexique Peace Corps | ~12 800 termes | voir `docs/corpus-v1.md` du repo DOKUN |

Les tar audio (`JML-fon-speech-v1/`, ~50 Go) et les clips extraits/checkpoints (`training_local/`)
sont exclus par `.gitignore` : trop lourds pour Git, et le corpus se retélécharge depuis Hugging Face :

```bash
huggingface-cli download JaimeMaLangue/JML-fon-speech-v1 --repo-type dataset --local-dir JML-fon-speech-v1
```

### Sources complémentaires identifiées (non encore rapatriées)

- `Professor/fongbe-speech-zenodo` (HF) — 13 581 clips ASR fon, tons préservés, **CC0**, ~1,35 Go, accès public.
- `African-Languages-Lab/fon-asr` et `gun-asr` (HF) — parole semi-spontanée fon/gun, CC BY 4.0, **accès manuel** (gated).

## Entraînement local (sans GPU, sans paiement)

Machine de dev : pas de GPU NVIDIA (Intel HD 520), 4 CPU, 7,6 Go RAM, `python3.12` + torch 2.3.1 CPU
(voir `requirements-training-local.txt`).

### Smoke test ASR (Whisper-tiny, encodeur gelé)

```bash
# 1) Extraire un sous-ensemble d'un tar (les disques sont quasi pleins : pas d'extraction complète)
tar -xf JML-fon-speech-v1/audio_transcribed_000.tar -C training_local/audio \
    -T /tmp/opencode_extract_list.txt   # liste = 800 train + 100 dev des splits DOKUN présents dans le tar 000

# 2) Entraîner + évaluer le WER dev avant/après
/usr/bin/python3.12 training_local/train_cpu_smoke.py --epochs 1 --train-n 800 --dev-eval 20 \
    --output training_local/models/whisper-tiny-fon-smoke
```

Résultats du premier smoke (29/12/2026, whisper-tiny, encodeur gelé, 800 clips train, 1 epoch) :

- WER dev (locuteur-disjoint) : **1,150 → 0,901** sur 20 clips, **0,893 sur 100 clips** après entraînement
  (baseline zero-shot : détection de langue aléatoire grec/portugais/italien ;
  après entraînement le modèle produit du fon tonal plausible)
- Loss d'entraînement : 6,46 (step 1) → 0,84 (step 200)
- Modèle sauvegardé en local uniquement (`training_local/models/whisper-tiny-fon-smoke/`, 145 Mo, non versionné)

### Suite prévue

1. ✅ Smoke terminé (800 clips) : WER dev 1,150 → 0,901 (20 clips), **0,893 sur 100 clips**.
2. ❌ Run 2 (terminé) : continuation depuis le smoke sur **4 000 clips**, lr 2e-5, 1 epoch.
   Loss train 0,74 → 0,41 mais **WER dev dégradé : 1,040 sur 20 clips et 1,024 sur 100 clips**
   (vs 0,893 pour le smoke) — sur-apprentissage du décodeur (encodeur gelé) avec boucles de
   répétition à la génération. **Le checkpoint smoke reste le meilleur modèle à ce jour** ;
   le run 2 est conservé en local uniquement, non déployé.
3. ✅ Diagnostic run 2 + pénalité de répétition (`--rep-penalty 1.15 --no-repeat 3`) :
   WER 100 clips dev **1,024 → 0,947** — les boucles expliquaient une partie de la chute,
   mais le sur-apprentissage de fond demeure (toujours derrière le smoke à 0,893).
4. ❌ Run 3 (terminé) : whisper-tiny neuf sur 4 000 clips, 1 000 steps, lr 5e-5, éval avec pénalité.
   Loss train 5,18 → 0,74 mais **WER dev 20 clips : 1,040 → 1,812** — la transcription commence
   correctement en fon puis dégénère en boucles de ponctuation (échec du comportement d'arrêt) :
   trop de steps du décodeur seul détruisent la génération, alors que le smoke (200 steps) l'améliore.
   Smoke + pénalité sur 100 clips : 0,920 (la pénalité dégrade le smoke, elle ne sert que pour le run 2).
   **Le smoke (0,893 / 100 clips, sans pénalité) reste le meilleur modèle.**
5. ✅ Run 4 (terminé) : arrêt précoce à 250 steps sur pool de 4 000 — WER dev 20 clips **1,150 → 0,933**,
   **0,875 sur 100 clips** : nouveau meilleur modèle (= smoke 0,893, léger avantage). Run 3 éval 100 clips
   sans pénalité : **2,997** (effondrement confirmé, modèle local supprimé).
6. ❌ Run 5 (terminé) : whisper-tiny, **encodeur dégelé**, lr 1e-5, 250 steps — WER dev 20 clips **1,150 → 1,027** :
   mieux que le zero-shot mais derrière le run 4 gelé. Dégeler l'encodeur à ce lr/dose ne suffit pas.
   **Le run 4 (0,875 / 100 clips) reste le meilleur modèle.**
7. ❌ Run 6 (terminé, sur disque interne) : **whisper-base**, encodeur gelé, lr 3e-5, 250 steps —
   WER dev 20 clips **1,349 → 1,190** (boucles de répétition, un exemple en cyrillique) : derrière le tiny du run 4.
8. ❌ Run 7 (terminé) : continuation du run 4 sur tranche neuve tar 002, 250 steps —
   WER dev 20 clips **0,933 → 1,303** (boucles de répétition). Pattern confirmé sur 7 runs :
   les entraînements **neufs et courts (≤250 steps)** améliorent (smoke, run 4) ;
   tout dépassement cumulé (~500+ steps décodeur, continuation, epochs longs) dégrade la génération.
   Diagnostics terminés : checkpoint-100 du run 7 = **1,169**, checkpoint-200 = **1,319**,
   run 7 + pénalité de répétition = **1,416** (20 clips) — dégradation immédiate et monotone
   dès la continuation, aucun sauvetage. **Le run 4 (0,875 / 100 clips) reste le meilleur modèle.**
9. ❌ Test inférence (terminé) : run 4 en **beam search (4 beams)** = WER 20 clips **1,137**
   (vs 0,933 en glouton) — le beam search dégrade aussi. Tous les leviers de génération testés
   (pénalité de répétition, beam search) dégradent le meilleur modèle : **greedy sans pénalité** reste la config.
   Conclusion de la phase CPU décodeur-seul : plafond atteint — seuls les runs neufs courts profitent
   (smoke 0,893, run 4 **0,875**) ; la suite exige un vrai fine-tuning complet (encodeur+décodeur, schedule)
   sur GPU, script prêt dans le repo DOKUN (`scripts/train_asr_whisper.py`).
   Incident 30/12 : le disque externe DONNEES s'est déconnecté (USB) au step ~170 du premier lancement —
   aucun checkpoint n'existait ; données intactes au retour du disque. Le script sauvegarde désormais
   un checkpoint tous les 100 steps. Deuxième déconnexion pendant le relancement (avant le step 100) :
   **l'entraînement a été migré sur le disque interne** (`~/ai-language-training`, clips + meilleur
   checkpoint copiés) — DONNEES ne sert plus que d'archive du corpus. Run 6 relancé sur disque interne.
10. Runs CPU plus gros par tranches (extraction tar par tar, suppression après usage) :
    whisper-base/small, plusieurs epochs — lent mais gratuit.
11. Bonus CC0 `Professor/fongbe-speech-zenodo` en appoint ; `gun-asr` dès l'accès HF accordé.
12. LLM LoRA (Bridge) : nécessite un GPU ≥16 Go — à lancer ponctuellement (cloud) quand le budget est validé.

## Contexte

Projet **ƉƆKUN** (PitchLab 2026) : plateforme de découverte/réservation d'expériences autour des
savoir-faire traditionnels de Porto-Novo (Bénin). Code applicatif : dépôt `pitchlab_dokun`
(Laravel) — Bridge (traduction FR↔fon), Voice (archives vocales), Learn/Play (gamification),
réservations FedaPay/KKiaPay.
