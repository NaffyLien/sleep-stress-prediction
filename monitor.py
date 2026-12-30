import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from evidently import Report, Dataset, DataDefinition, Regression
from evidently.presets import DataDriftPreset, RegressionPreset
from prepare import preparer_donnees

# 1. Charger les données et préparer
pf = pd.read_csv("Sleep_health_and_lifestyle_dataset.csv")
pf_prepared = preparer_donnees(pf)
# Garder exactement les colonnes apprises par le modèle
colonnes = joblib.load("features.pkl") + ["Stress Level"]
pf_prepared = pf_prepared.reindex(columns=colonnes, fill_value=0)

label = pf_prepared["Stress Level"]
feats = pf_prepared.drop("Stress Level", axis=1)

# 2. Séparer référence (entraînement) et nouvelles données (simulation de production)
X_train, X_test, y_train, y_test = train_test_split(
    feats, label, test_size=0.2, random_state=42
)

# 3. Charger le modèle et prédire
model = joblib.load("Model.pkl")
X_test_pred = X_test.copy()
X_test_pred["prediction"] = model.predict(X_test)

X_train_pred = X_train.copy()
X_train_pred["prediction"] = model.predict(X_train)

# 4. Ajouter la vraie cible pour évaluer la performance
X_train_pred["target"] = y_train.values
X_test_pred["target"] = y_test.values

# 5. Créer le rapport Evidently
report = Report([DataDriftPreset(), RegressionPreset()])

definition = DataDefinition(
    regression=[Regression(target="target", prediction="prediction")]
)
reference = Dataset.from_pandas(X_train_pred, data_definition=definition)
current = Dataset.from_pandas(X_test_pred, data_definition=definition)

resultat = report.run(current_data=current, reference_data=reference)

# 6. Sauvegarder le rapport en HTML
resultat.save_html("evidently_report.html")
print("Rapport de monitoring généré : evidently_report.html ")
