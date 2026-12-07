# Classification de la rétinopathie diabétique (ResNet50)

[![CI](https://github.com/Laila2345/diabetic-retinopathy-classification/actions/workflows/ci.yml/badge.svg)](https://github.com/Laila2345/diabetic-retinopathy-classification/actions/workflows/ci.yml)

Modèle de deep learning qui classe une image du fond d'œil en **5 stades de rétinopathie diabétique** (pas de rétinopathie, légère, modérée, sévère, proliférante), avec une **API REST** de prédiction, une interface web et une **explication Grad-CAM** des décisions.

> ⚠️ Projet pédagogique : ce modèle n'est pas un dispositif médical et ne remplace pas l'avis d'un ophtalmologue.

## Origine du projet

Ce dépôt est ma **réimplémentation personnelle** d'un projet de deep learning réalisé en équipe en 2025-2026 à l'Université Ibn Zohr, avec **Chaimae Ben Cheikhe, Nour el houda Hamidi et El bahia Taimouria**, sous l'encadrement du **Pr Mustapha Aatila**.

| | Projet d'équipe (2025-2026) | Cette réimplémentation |
|---|---|---|
| Modèle | ResNet50 + fine-tuning + Focal Loss | ResNet50 + fine-tuning (2 phases) + Focal Loss + poids de classes |
| Données | 2 995 images équilibrées (Kaggle) | Dataset Kaggle « 224x224 Gaussian filtered » (3 662 images, déséquilibré) |
| Résultats | 80,7 % d'accuracy (validation), 95,9 % de macro-AUC | Voir [Résultats](#résultats) |
| Déploiement | Django REST Framework + SQLite | FastAPI + Streamlit, Grad-CAM, tests et CI |

Le code de ce dépôt a été réécrit entièrement ; les résultats ci-dessous sont ceux de mon propre entraînement.

## Fonctionnalités

- **Préparation des données** : détection automatique du dossier du dataset (un sous-dossier par stade), suppression des images corrompues, découpage stratifié 70 / 20 / 10 (train / validation / test).
- **Augmentation** : retournements, rotations, zoom, contraste (train uniquement).
- **Transfer learning en 2 phases** :
  1. ResNet50 pré-entraîné sur ImageNet gelé, seule la tête de classification est entraînée ;
  2. fine-tuning des 100 dernières couches du ResNet50 (BatchNorm gelées) avec un taux d'apprentissage faible.
- **Focal Loss + poids de classes** pour compenser le déséquilibre et les stades difficiles (modéré).
- **Évaluation sur un jeu de test jamais vu** : accuracy, macro-AUC, précision / rappel / F1 par stade, matrice de confusion, courbes ROC un-contre-tous, courbes d'apprentissage.
- **Grad-CAM** : carte de chaleur des zones de l'image qui ont le plus influencé la prédiction.
- **API REST FastAPI** et **interface Streamlit**.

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

Placer le modèle entraîné dans `models/model.keras` (ou définir `MODEL_URL` pour le télécharger, par exemple depuis une release GitHub), puis :

```bash
uvicorn api.main:app            # API : http://localhost:8000/docs
streamlit run ui/app.py         # interface : http://localhost:8501
```

| Méthode | Route | Description |
|---|---|---|
| GET | `/health` | État de l'API et présence du modèle |
| GET | `/classes` | Les 5 stades |
| POST | `/predict` | Image (multipart, champ `file`) → stade prédit et probabilités ; `?gradcam=true` ajoute la carte Grad-CAM (PNG base64) |

## Résultats

*À compléter après l'entraînement sur Kaggle* (copier `outputs/metrics.md` et les figures `confusion_matrix.png`, `roc_curves.png`, `training_curves.png` dans `docs/`).

## Tests

`pytest` vérifie la détection du dataset et le rejet des images corrompues, le découpage stratifié, les poids de classes, le modèle (sorties, dégel des couches), les métriques et figures, l'API (prédiction, Grad-CAM, image invalide, modèle absent) et lance un **entraînement complet de bout en bout** sur un petit jeu d'images synthétiques. La CI GitHub Actions exécute ces tests et construit l'image Docker à chaque push.

## Limites et pistes

- Dataset de taille modeste et déséquilibré ; le stade « modéré » est souvent confondu avec ses voisins.
- Validation sur un dataset externe (Messidor, EyePACS) nécessaire avant toute conclusion clinique.
- Pistes : EfficientNet / Vision Transformer, prétraitement de Ben Graham, régression ordinale (les stades sont ordonnés), score Kappa quadratique.

Réalisé par **Laila Anflousse**, Master 2 Ingénierie Logicielle, Faculté des Sciences d'Agadir.
