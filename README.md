---
title: Sleep Stress Prediction
emoji: 😴
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 4.44.0
app_file: app.py
pinned: false
---

# 😴 Sleep Stress Prediction

Application d'Intelligence Artificielle qui prédit le **niveau de stress** d'une personne à partir de ses habitudes de sommeil et de son mode de vie.

## 🎯 Objectif du projet

Prédire la variable `Stress Level` (comprise entre 3 et 8 dans le dataset) à partir de 8 caractéristiques :
- **Âge** (`Age`)
- **Durée du sommeil** (`Sleep Duration`)
- **Qualité du sommeil** (`Quality of Sleep`)
- **Niveau d'activité physique** (`Physical Activity Level`)
- **Tension artérielle** (`Blood Pressure` — séparée en systolique/diastolique)
- **Genre** (`Gender`)
- **Profession** (`Occupation`)
- **Catégorie d'IMC** (`BMI Category`)

## 🧠 Le modèle

- **Algorithme** : `RandomForestRegressor` (forêt aléatoire de 100 arbres de décision)
- **Bibliothèque** : `scikit-learn`
- **Type de tâche** : Régression (prédire une valeur numérique continue)
- **Données d'entraînement** : `Sleep_health_and_lifestyle_dataset.csv` (374 lignes, 80% entraînement / 20% test)
- **Performances** :
  - **MAE** (Erreur Moyenne Absolue) : ~0.04 → le modèle se trompe en moyenne de 0.04 point
  - **R²** : ~0.99 → le modèle explique 99% de la variance des données

### ⚙️ Pré-traitement des données

Avant d'entraîner le modèle, les données brutes subissent plusieurs transformations :
1. Suppression de `Person ID` (identifiant inutile pour la prédiction)
2. Séparation de `Blood Pressure` ("126/83") en deux colonnes numériques `BP_Systolic` et `BP_Diastolic`
3. Encodage des variables catégorielles (`Gender`, `Occupation`, `BMI Category`) en colonnes binaires (0/1) via `pd.get_dummies()`
4. Sauvegarde de la liste des colonnes attendues (`features.pkl`) pour garantir que l'API reçoit exactement les mêmes colonnes que pendant l'entraînement

## 🔄 Pipeline ML (cycle de vie du projet)

Ce projet suit le pipeline complet d'un projet IA :

```
[CSV] → [Préparation] → [Entraînement sklearn] → [MLflow] → [Model.pkl]
                                    ↑ ↓
                    [Monitor: Evidently] [FastAPI / Gradio]
                                    ↑ ↓ 
        [Données de production] ← [Déploiement HF] ← [GitHub CI/CD]
```

1. **Entraînement** : `train.py` prépare les données et entraîne le `RandomForestRegressor`.
2. **MLflow** : suivi des expériences (paramètres, métriques MAE/R², modèle enregistré).
3. **Code & API** : `prepare.py` (fonction de préparation réutilisable) + `app.py` (API FastAPI / interface Gradio).
4. **CI/CD** : workflow GitHub Actions (`.github/workflows/ci.yml`) qui vérifie à chaque push que l'entraînement et l'API fonctionnent.
5. **Déploiement** : application déployée sur **Hugging Face Spaces** (SDK Gradio + ZeroGPU).
6. **Monitoring** : `monitor.py` génère un rapport **Evidently AI** (`evidently_report.html`) pour surveiller le Data Drift et les performances.

## 🖥️ Fonctionnalités de l'application

L'interface Gradio permet de :
- Saisir les caractéristiques d'un individu (âge, sommeil, activité, tension, etc.)
- Obtenir instantanément une prédiction du **Stress Level**
- Bloquer les entrées invalides (valeurs ≤ 0 ou champs vides) avec un message d'erreur clair

L'API expose également un endpoint REST :
- `POST /predict` : envoie un JSON avec les caractéristiques, retourne `{"stress_level_predit": ...}`

## 📁 Structure du projet

| Fichier | Rôle |
|---|---|
| `train.py` | Entraînement du modèle + MLflow + sauvegarde `Model.pkl` et `features.pkl` |
| `prepare.py` | Fonction `preparer_donnees()` (nettoyage, séparation tension, encodage) |
| `app.py` | API FastAPI + interface Gradio (déployée sur HF Spaces) |
| `monitor.py` | Génération du rapport Evidently AI |
| `requirements.txt` | Dépendances Python |
| `.github/workflows/ci.yml` | Pipeline CI/CD GitHub Actions |
| `Model.pkl` | Modèle entraîné (RandomForestRegressor) |
| `features.pkl` | Liste des colonnes attendues par le modèle |
| `Sleep_health_and_lifestyle_dataset.csv` | Dataset source |

## 🚀 Lancer le projet en local

```bash
# 1. Installer les dépendances
pip install -r requirements.txt

# 2. Entraîner le modèle (génère Model.pkl et features.pkl)
python train.py

# 3. Lancer l'API / l'interface
uvicorn app:app --reload
# ou pour Gradio :
python app.py

Puis ouvrir :

API Swagger : http://127.0.0.1:8000/docs

Interface Gradio : http://127.0.0.1:7860

🌐 Déploiement
L'application est déployée sur Hugging Face Spaces :
👉 https://huggingface.co/spaces/NaffyLien/sleep_stress_prediction