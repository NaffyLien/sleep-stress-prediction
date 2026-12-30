# Sleep Stress Prediction API

Projet IA de prédiction du niveau de stress (`Stress Level`) à partir du dataset `Sleep_health_and_lifestyle_dataset.csv`.

## Pipeline
1. Entraînement avec `scikit-learn` (RandomForestRegressor)
2. Suivi des expériences avec `MLflow`
3. API de prédiction avec `FastAPI`
4. CI/CD avec GitHub
5. Conteneurisation avec Docker
6. Monitoring avec Evidently AI (à venir)

## Lancer l'API
```bash
pip install -r requirements.txt
uvicorn app:app --reload
---
title: Sleep Stress Prediction
emoji: 📉
colorFrom: blue
colorTo: yellow
sdk: gradio
sdk_version: 6.34.0
python_version: '3.12'
app_file: app.py
pinned: false
license: mit
---

Check out the configuration reference at https://huggingface.co/docs/hub/spaces-config-reference
