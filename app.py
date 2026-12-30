import gradio as gr
from fastapi import FastAPI
import pandas as pd
import joblib
from prepare import preparer_donnees

# Votre logique FastAPI existante
app = FastAPI()
model = joblib.load("Model.pkl")
features_attendues = joblib.load("features.pkl")

@app.post("/predict")
def predict(data: dict):
    df = pd.DataFrame([data])
    df_prepared = preparer_donnees(df)
    df_prepared = df_prepared.reindex(columns=features_attendues, fill_value=0)
    prediction = model.predict(df_prepared)[0]
    return {"stress_level_predit": round(float(prediction), 2)}

# Envelopper avec Gradio
def gradio_predict(age, sleep_duration, quality, activity, bp_sys, bp_dia, gender, occupation, bmi):
    # 1. Vérification des valeurs numériques
    if age <= 0 or sleep_duration <= 0 or quality <= 0 or activity <= 0:
        return "❌ Erreur : l'âge, la durée de sommeil, la qualité et l'activité doivent être > 0."
    if bp_sys <= 0 or bp_dia <= 0:
        return "❌ Erreur : la tension artérielle doit être > 0."

    # 2. Vérification des textes
    if not gender.strip() or not occupation.strip() or not bmi.strip():
        return "❌ Erreur : le genre, la profession et la catégorie IMC ne peuvent pas être vides."

    data = {
        "Age": age,
        "Sleep Duration": sleep_duration,
        "Quality of Sleep": quality,
        "Physical Activity Level": activity,
        "Blood Pressure": f"{bp_sys}/{bp_dia}",
        "Gender": gender,
        "Occupation": occupation,
        "BMI Category": bmi
    }
    df = pd.DataFrame([data])
    df_prepared = preparer_donnees(df)
    df_prepared = df_prepared.reindex(columns=features_attendues, fill_value=0)
    prediction = model.predict(df_prepared)[0]
    return round(float(prediction), 2)

demo = gr.Interface(
    fn=gradio_predict,
       inputs=[
        gr.Number(label="Age", value=30),
        gr.Number(label="Sleep Duration", value=7.0),
        gr.Number(label="Quality of Sleep", value=7),
        gr.Number(label="Physical Activity Level", value=60),
        gr.Number(label="BP Systolic", value=120),
        gr.Number(label="BP Diastolic", value=80),
        gr.Textbox(label="Gender", value="Male"),
        gr.Textbox(label="Occupation", value="Doctor"),
        gr.Textbox(label="BMI Category", value="Normal")
    ],
    outputs=gr.Number(label="Stress Level prédit"),
    title="Sleep Stress Prediction"
)

# Monter FastAPI sur Gradio
app = gr.mount_gradio_app(app, demo, path="/")