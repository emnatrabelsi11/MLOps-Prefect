"""Pipeline modulaire de classification Customer Churn (Atelier 2 MLOps)."""

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def prepare_data(file_path="Churn_Modelling.csv", scaler=None):
    """Charger le CSV et retourner les jeux train/test ainsi que le scaler.

    Les 11 variables sont produites par l'encodage one-hot de Geography et Gender.
    Si scaler est fourni (mode evaluation), le reutiliser sans le re-entrainer.
    """
    data = pd.read_csv(file_path)
    required = {"RowNumber", "CustomerId", "Surname", "Exited", "Geography", "Gender"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"Colonnes manquantes dans {file_path}: {sorted(missing)}")

    x = data.drop(columns=["RowNumber", "CustomerId", "Surname", "Exited"])
    x = pd.get_dummies(x, columns=["Geography", "Gender"], drop_first=True, dtype=int)
    y = data["Exited"]

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=1
    )

    if scaler is None:
        scaler = StandardScaler()
        x_train = scaler.fit_transform(x_train)
    else:
        if getattr(scaler, "feature_names_in_", None) is not None:
            expected = list(scaler.feature_names_in_)
            if set(expected) != set(x_train.columns):
                raise ValueError(
                    "Les variables du CSV ne correspondent pas au scaler sauvegarde."
                )
            x_train = x_train[expected]
            x_test = x_test[expected]
        x_train = scaler.transform(x_train)

    x_test = scaler.transform(x_test)
    return x_train, x_test, y_train, y_test, scaler


def train_model(x_train, y_train):
    """Entrainer un Random Forest sur les donnees preparees."""
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(x_train, y_train)
    return model


def evaluate_model(model, x_test, y_test):
    """Afficher les indicateurs de performance du modele."""
    y_pred = model.predict(x_test)
    print("=== Evaluation du modele ===")
    print(f"accuracy  : {accuracy_score(y_test, y_pred):.4f}")
    print(f"precision : {precision_score(y_test, y_pred, zero_division=0):.4f}")
    print(f"recall    : {recall_score(y_test, y_pred, zero_division=0):.4f}")
    print(f"f1        : {f1_score(y_test, y_pred, zero_division=0):.4f}")
    print("\nMatrice de confusion :")
    print(confusion_matrix(y_test, y_pred))
    print("\nRapport de classification :")
    print(classification_report(y_test, y_pred, zero_division=0))


def save_model(model, scaler, model_path="model.joblib", scaler_path="scaler.joblib"):
    """Sauvegarder le modele et le scaler appris pendant l'entrainement."""
    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)
    print(f"Modele sauvegarde dans {model_path}")
    print(f"Scaler sauvegarde dans {scaler_path}")


def load_model(model_path="model.joblib"):
    """Recharger le modele deja entraine."""
    model = joblib.load(model_path)
    print(f"Modele charge depuis {model_path}")
    return model
