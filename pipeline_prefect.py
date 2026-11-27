"""Pipeline Machine Learning orchestre avec Prefect."""

import argparse
import subprocess
import sys

import joblib
from prefect import task, flow

from main import (
    prepare_data,
    train_model,
    save_model,
    load_model,
    evaluate_model,
)

FILES = [
    "main.py",
    "model_pipeline.py",
    "pipeline_prefect.py",
]


# ==========================
# INSTALLATION
# ==========================


@task(name="install-dependencies")
def install_dependencies():
    """Installer les dependances du projet."""
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-r", "requirements.txt"],
        check=True,
    )


# ==========================
# TASKS DE SUIVI DU CODE
# ==========================


@task(name="format-code")
def format_code():
    """Formater le code avec Black."""
    subprocess.run(
        [sys.executable, "-m", "black", *FILES],
        check=True,
    )


@task(name="quality-code")
def quality_code():
    """Verifier la qualite du code avec Pylint."""
    subprocess.run(
        [sys.executable, "-m", "pylint", *FILES],
        check=True,
    )


@task(name="security-code")
def security_code():
    """Verifier les risques moyens et eleves avec Bandit."""
    subprocess.run(
        [sys.executable, "-m", "bandit", "-ll", *FILES],
        check=True,
    )


@task(name="unit-tests")
def unit_tests():
    """Executer les tests avec Pytest."""
    subprocess.run(
        [sys.executable, "-m", "pytest", "test_pipeline.py", "-v"],
        check=True,
    )


# ==========================
# TASKS MACHINE LEARNING
# ==========================


@task(name="prepare-data")
def task_prepare_data(scaler=None):
    """Preparer les donnees du fichier CSV."""
    return prepare_data("Churn_Modelling.csv", scaler=scaler)


@task(name="train-model")
def task_train_model(x_train, y_train):
    """Entrainer le modele Random Forest."""
    return train_model(x_train, y_train)


@task(name="save-model")
def task_save_model(model, scaler):
    """Sauvegarder le modele et le scaler."""
    save_model(model, scaler)


@task(name="load-model")
def task_load_model():
    """Charger le modele et le scaler sauvegardes."""
    model = load_model()
    scaler = joblib.load("scaler.joblib")
    return model, scaler


@task(name="evaluate-model")
def task_evaluate_model(model, x_test, y_test):
    """Evaluer les performances du modele."""
    evaluate_model(model, x_test, y_test)


# ==========================
# FLOWS
# ==========================


@flow(name="code", log_prints=True)
def flow_code():
    """Executer les verifications du code."""
    format_code()
    quality_code()
    security_code()
    unit_tests()


@flow(name="all", log_prints=True)
def flow_all():
    """Executer le pipeline complet."""
    install_dependencies()

    flow_code()

    x_train, x_test, y_train, y_test, scaler = task_prepare_data()
    model = task_train_model(x_train, y_train)
    task_save_model(model, scaler)
    task_evaluate_model(model, x_test, y_test)


@flow(name="train", log_prints=True)
def flow_train():
    """Preparer, entrainer et sauvegarder le modele."""
    x_train, _, y_train, _, scaler = task_prepare_data()
    model = task_train_model(x_train, y_train)
    task_save_model(model, scaler)


@flow(name="evaluate", log_prints=True)
def flow_evaluate():
    """Charger et evaluer le modele sauvegarde."""
    model, scaler = task_load_model()
    _, x_test, _, y_test, _ = task_prepare_data(scaler)
    task_evaluate_model(model, x_test, y_test)


# ==========================
# SCRIPT PRINCIPAL
# ==========================


FLOWS = {
    "all": flow_all,
    "train": flow_train,
    "entrainement": flow_train,
    "evaluate": flow_evaluate,
    "code": flow_code,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--flow", choices=FLOWS.keys(), required=True)
    args = parser.parse_args()
    FLOWS[args.flow]()
