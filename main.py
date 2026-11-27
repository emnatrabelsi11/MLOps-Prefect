"""Lancer le pipeline Machine Learning depuis Ubuntu."""

import argparse
import joblib

from model_pipeline import (
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)


def main():
    """Selectionner les operations a executer."""
    parser = argparse.ArgumentParser(description="Customer Churn")
    parser.add_argument("--data", default="Churn_Modelling.csv")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--evaluate", action="store_true")

    args = parser.parse_args()

    if not args.train and not args.evaluate:
        parser.print_help()
        return

    if args.train:
        print("Preparation des donnees...")
        x_train, x_test, y_train, y_test, scaler = prepare_data(args.data)

        print("Entrainement du modele...")
        model = train_model(x_train, y_train)
        save_model(model, scaler)

        if args.evaluate:
            evaluate_model(model, x_test, y_test)

    elif args.evaluate:
        scaler = joblib.load("scaler.joblib")
        _, x_test, _, y_test, _ = prepare_data(args.data, scaler=scaler)
        model = load_model()
        evaluate_model(model, x_test, y_test)


if __name__ == "__main__":
    main()
