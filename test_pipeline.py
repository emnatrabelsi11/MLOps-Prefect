
"""Tests unitaires du pipeline Machine Learning."""

from sklearn.ensemble import RandomForestClassifier
from model_pipeline import prepare_data, train_model


def test_prepare_data():
    """Verifier les dimensions des donnees preparees."""
    x_train, x_test, y_train, y_test, scaler = prepare_data(
        "Churn_Modelling.csv"
    )

    assert x_train.shape == (8000, 11)
    assert x_test.shape == (2000, 11)
    assert len(y_train) == 8000
    assert len(y_test) == 2000
    assert scaler is not None


def test_train_model():
    """Verifier que le modele est correctement entraine."""
    x_train, _, y_train, _, _ = prepare_data(
        "Churn_Modelling.csv"
    )

    model = train_model(x_train, y_train)

    assert isinstance(model, RandomForestClassifier)
    assert model.n_features_in_ == 11


def test_prediction():
    """Verifier les predictions du modele."""
    x_train, x_test, y_train, _, _ = prepare_data(
        "Churn_Modelling.csv"
    )

    model = train_model(x_train, y_train)
    predictions = model.predict(x_test)

    assert len(predictions) == 2000
    assert set(predictions).issubset({0, 1})
