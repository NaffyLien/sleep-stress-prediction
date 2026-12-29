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
    data = {
        "Age": age, "Sleep Duration": sleep_duration, "Quality of Sleep": quality,
        "Physical Activity Level": activity, "Blood Pressure": f"{bp_sys}/{bp_dia}",
        "Gender": gender, "Occupation": occupation, "BMI Category": bmi
    }
    return predict(data)["stress_level_predit"]

demo = gr.Interface(
    fn=gradio_predict,
    inputs=[
        gr.Number(label="Age"), gr.Number(label="Sleep Duration"),
        gr.Number(label="Quality of Sleep"), gr.Number(label="Physical Activity Level"),
        gr.Number(label="BP Systolic"), gr.Number(label="BP Diastolic"),
        gr.Textbox(label="Gender"), gr.Textbox(label="Occupation"), gr.Textbox(label="BMI Category")
    ],
    outputs=gr.Number(label="Stress Level prédit"),
    title="Sleep Stress Prediction"
)

# Monter FastAPI sur Gradio
app = gr.mount_gradio_app(app, demo, path="/")