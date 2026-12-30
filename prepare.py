import pandas as pd

def preparer_donnees(df: pd.DataFrame) -> pd.DataFrame:
    """Transforme un DataFrame brut en features numériques attendues par le modèle."""
    df = df.copy()

    if "Person ID" in df.columns:
        df = df.drop("Person ID", axis=1)

    # Blood Pressure -> 2 colonnes numériques
    df[["BP_Systolic", "BP_Diastolic"]] = df["Blood Pressure"].str.split("/", expand=True)
    df["BP_Systolic"] = pd.to_numeric(df["BP_Systolic"])
    df["BP_Diastolic"] = pd.to_numeric(df["BP_Diastolic"])
    df = df.drop("Blood Pressure", axis=1)

    # Encodage des catégories
    df = pd.get_dummies(df, columns=["Gender", "Occupation", "BMI Category"])

    return df