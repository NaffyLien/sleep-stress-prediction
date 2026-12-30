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

