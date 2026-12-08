# Classification de la rétinopathie diabétique (ResNet50)

[![CI](https://github.com/Laila2345/diabetic-retinopathy-classification/actions/workflows/ci.yml/badge.svg)](https://github.com/Laila2345/diabetic-retinopathy-classification/actions/workflows/ci.yml)

Modèle de deep learning qui classe une image du fond d'œil en **5 stades de rétinopathie diabétique** (pas de rétinopathie, légère, modérée, sévère, proliférante), avec une **API REST** de prédiction, une interface web et une **explication Grad-CAM** des décisions.

> ⚠️ Projet pédagogique : ce modèle n'est pas un dispositif médical et ne remplace pas l'avis d'un ophtalmologue.

## Origine du projet

Projet **personnel**, inspiré d'un projet étudiant de deep learning présenté à l'Université Cadi Ayyad (FSSM, 2025-2026) sur le même sujet (ResNet50 + transfer learning + Focal Loss). Je n'ai pas repris son code : tout le code de ce dépôt a été écrit pour ce projet et les résultats ci-dessous sont ceux de mon propre entraînement.

Par rapport à cette approche, j'ai ajouté une évaluation sur un **jeu de test jamais vu** (le découpage est fait avant toute augmentation, sans images dupliquées entre entraînement et évaluation), l'**explication Grad-CAM**, un **historique des analyses en SQLite**, une API REST, des tests automatisés, une CI et un déploiement Docker.

## Fonctionnalités

- **Préparation des données** : détection automatique du dossier du dataset (un sous-dossier par stade), suppression des images corrompues, découpage stratifié 70 / 20 / 10 (train / validation / test).
- **Augmentation** : retournements, rotations, zoom, contraste (train uniquement).
- **Transfer learning en 2 phases** :
  1. ResNet50 pré-entraîné sur ImageNet gelé, seule la tête de classification est entraînée ;
  2. fine-tuning du ResNet50 (couches BatchNorm gelées) avec un taux d'apprentissage faible ; les meilleurs poids (validation) sont rechargés à la fin.
- **Focal Loss + poids de classes** pour compenser le déséquilibre et les stades difficiles (modéré).
- **Évaluation sur un jeu de test jamais vu** : accuracy, macro-AUC, précision / rappel / F1 par stade, matrice de confusion, courbes ROC un-contre-tous, courbes d'apprentissage.
- **Grad-CAM** : carte de chaleur des zones de l'image qui ont le plus influencé la prédiction.
- **Historique des analyses** (SQLite) : date, image, stade, confiance et vignette, consultable dans l'interface et via l'API.
- **API REST FastAPI** et **interface Streamlit** (onglets Analyse, Historique, Performances du modèle).

## Architecture

```
Image 224×224 ──▶ ResNet50 (ImageNet) ──▶ Global Average Pooling ──▶ Dropout 0,5 ──▶ Dense 5 + softmax
                       │
                       └── dernier bloc convolutif ──▶ Grad-CAM
```

| Module | Rôle |
|---|---|
| `retina/data.py` | Recherche du dataset, vérification des images, découpage stratifié, pipelines `tf.data` avec augmentation |
| `retina/model.py` | ResNet50 + tête de classification, dégel des couches, Focal Loss |
| `retina/train.py` | Entraînement en 2 phases, callbacks (checkpoint, early stopping, réduction du learning rate), rapport final |
| `retina/evaluation.py` | Métriques et figures sur le jeu de test |
| `retina/predict.py` | Chargement du modèle, prédiction d'une image, Grad-CAM |
| `retina/history.py` | Historique des analyses en SQLite |
| `api/main.py` | API REST FastAPI |
| `ui/app.py` | Interface Streamlit |
| `notebooks/train_on_kaggle.ipynb` | Entraînement sur GPU Kaggle |

## Entraîner le modèle (Kaggle, GPU gratuit)

1. Importer `notebooks/train_on_kaggle.ipynb` sur Kaggle (*File → Import Notebook*).
2. *Add Input* : dataset `sovitrath/diabetic-retinopathy-224x224-gaussian-filtered`.
3. *Settings* : accélérateur **GPU** et **Internet** activé, puis *Run All*.
4. Récupérer `outputs/model.keras` et les figures dans l'onglet *Output*.

En local (GPU conseillé) :

```bash
pip install -r requirements.txt
python -m retina.train --data-dir chemin/vers/images --output-dir outputs
```

## Utiliser le modèle

### Démo en un clic (Docker)

1. Télécharger `model.keras` depuis la [release v1.0.0](https://github.com/Laila2345/diabetic-retinopathy-classification/releases/latest) et le placer dans `models/`.
2. Lancer Docker Desktop, puis `docker compose up --build` (ou double-cliquer sur `lancer-demo.bat` sous Windows).
3. Interface : http://localhost:8501 · API : http://localhost:8000/docs. L'historique est conservé dans `data/history.db`.

### Sans Docker

Placer le modèle entraîné dans `models/model.keras` (ou définir `MODEL_URL` pour le télécharger depuis la release), puis :

```bash
uvicorn api.main:app            # API : http://localhost:8000/docs
streamlit run ui/app.py         # interface : http://localhost:8501
```

| Méthode | Route | Description |
|---|---|---|
| GET | `/health` | État de l'API et présence du modèle |
| GET | `/classes` | Les 5 stades |
| POST | `/predict` | Image (multipart, champ `file`) → stade prédit et probabilités ; `?gradcam=true` ajoute la carte Grad-CAM (PNG base64) ; l'analyse est enregistrée dans l'historique (`?save=false` pour ne pas l'enregistrer) |
| GET | `/history` | Dernières analyses et statistiques par stade |
| DELETE | `/history/{id}` · `/history` | Supprimer une analyse · vider l'historique |

## Résultats

Entraînement sur GPU Kaggle (dataset « 224x224 Gaussian filtered », 3 662 images), évaluation sur **366 images de test jamais vues** pendant l'entraînement :

| Accuracy | AUC macro | F1 macro |
|:---:|:---:|:---:|
| **75,7 %** | **0,918** | 0,508 |

| Stade | Précision | Rappel | F1 | AUC | Images de test |
|---|---:|---:|---:|---:|---:|
| 0 · Pas de rétinopathie | 93,1 % | 96,7 % | 94,9 % | 0,990 | 181 |
| 1 · Légère | 43,5 % | 54,1 % | 48,2 % | 0,882 | 37 |
| 2 · Modérée | 63,9 % | 76,0 % | 69,4 % | 0,900 | 100 |
| 3 · Sévère | 55,6 % | 26,3 % | 35,7 % | 0,938 | 19 |
| 4 · Proliférante | 25,0 % | 3,4 % | 6,1 % | 0,882 | 29 |

<p align="center">
  <img src="docs/figures/confusion_matrix.png" width="48%" alt="Matrice de confusion">
  <img src="docs/figures/roc_curves.png" width="48%" alt="Courbes ROC">
</p>
<p align="center"><img src="docs/figures/training_curves.png" width="90%" alt="Courbes d'apprentissage"></p>

**Lecture des résultats**

- Le modèle distingue très bien un œil **sain d'un œil malade** (rappel de 96,7 % sur « pas de rétinopathie », AUC 0,99) : c'est l'usage principal d'un outil de dépistage.
- Les stades **sévère** et **proliférant** sont rares (19 et 29 images de test) et sont surtout confondus avec le stade **modéré** (voir la matrice de confusion). Leurs AUC (0,94 et 0,88) montrent que le modèle les classe pourtant au-dessus des autres stades : un seuil de décision adapté ou plus de données améliorerait leur rappel.
- Les scores sont mesurés sans images dupliquées entre entraînement et évaluation ; ils ne sont pas directement comparables à des scores obtenus après sur-échantillonnage avant le découpage.

Les valeurs détaillées sont dans [`docs/metrics.json`](docs/metrics.json).

## Tests

`pytest` vérifie la détection du dataset et le rejet des images corrompues, le découpage stratifié, les poids de classes, le modèle (sorties, dégel des couches), les métriques et figures, l'API (prédiction, Grad-CAM, image invalide, modèle absent, historique), l'historique SQLite, l'interface Streamlit et lance un **entraînement complet de bout en bout** sur un petit jeu d'images synthétiques. La CI GitHub Actions exécute ces tests et construit l'image Docker à chaque push.

## Limites et pistes

- Dataset de taille modeste et déséquilibré ; les stades sévère et proliférant ont un rappel faible (souvent prédits « modéré »).
- Validation sur un dataset externe (Messidor, EyePACS) nécessaire avant toute conclusion clinique.
- Pistes : EfficientNet / Vision Transformer, prétraitement de Ben Graham, régression ordinale (les stades sont ordonnés), score Kappa quadratique, seuils de décision par classe pour privilégier le rappel des stades graves.

Réalisé par **Laila Anflousse**, Master 2 Ingénierie Logicielle, Faculté des Sciences d'Agadir.
