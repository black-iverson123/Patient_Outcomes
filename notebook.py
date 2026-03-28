#!/usr/bin/env python

import pandas as pd
import numpy as np
from ucimlrepo import fetch_ucirepo
from sklearn.metrics import (roc_auc_score, f1_score, recall_score, precision_score, accuracy_score)
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from imblearn.over_sampling import SMOTENC, SMOTE
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import train_test_split
import mlflow
import mlflow.sklearn
import click
import json


def load_data():
    data = fetch_ucirepo(id=890)
    features_df = pd.DataFrame(data.data.features)
    target_df = pd.DataFrame(data.data.targets)
    df = pd.concat([features_df, target_df], axis=1)
    return df


def create_x_y(df, selected_features: list, target_col: str, test_size=0.2, random_state=42, stratify=False):
    X = df[selected_features]
    y = df[target_col]

    binary_indices = [i for i, col in enumerate(X.columns) if X[col].nunique() == 2]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state,
        stratify=y if stratify else None
    )

    if binary_indices:
        sm = SMOTENC(categorical_features=binary_indices, random_state=random_state)
    else:
        sm = SMOTE(random_state=random_state)

    X_train, y_train = sm.fit_resample(X_train, y_train)

    # Standardize features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test


def poly_transform(X_train, X_test, selected_features: list, y, interaction_only=False, k=50):
    poly = PolynomialFeatures(degree=2, interaction_only=interaction_only, include_bias=False)
    X_train_poly = poly.fit_transform(X_train)
    X_test_poly = poly.transform(X_test)
    poly_features = poly.get_feature_names_out(selected_features)

    X_train_poly_df = pd.DataFrame(X_train_poly, columns=poly_features)
    X_test_poly_df = pd.DataFrame(X_test_poly, columns=poly_features)

    selector = SelectKBest(score_func=f_classif, k=k)
    selector.fit(X_train_poly_df, y)
    selected_cols = X_train_poly_df.columns[selector.get_support()]

    return X_train_poly_df[selected_cols], X_test_poly_df[selected_cols]


def train_models(X_train, X_test, y_train, y_test, experiment_name: str = ""):
    mlflow.set_experiment(experiment_name)

    lg_params = {
        "max_iter": 1000, "C": 0.1, "penalty": "l1", "solver": "saga"
    }
    rf_params = {
        "max_depth": 20, "min_samples_leaf": 1, "min_samples_split": 2, "n_estimators": 200
    }

    models = {
        "LogisticRegression": {"model": LogisticRegression(**lg_params), "threshold": 0.62363},
        "RandomForest": {"model": RandomForestClassifier(**rf_params), "threshold": 0.520}
    }

    run_ids = {}

    for name, cfg in models.items():
        with mlflow.start_run(run_name=name) as run:
            model = cfg["model"]
            threshold = cfg["threshold"]

            mlflow.log_params(cfg["model"].get_params())

            model.fit(X_train, y_train)

            mlflow.sklearn.log_model(model, name=name)

            # Predict
            if hasattr(model, "predict_proba"):
                y_prob = model.predict_proba(X_test)[:, 1]
            else:
                y_prob = model.decision_function(X_test)

            y_pred = (y_prob >= threshold).astype(int)

            # Log metrics
            mlflow.log_metrics({
                f"{name}_accuracy": accuracy_score(y_test, y_pred),
                f"{name}_precision": precision_score(y_test, y_pred),
                f"{name}_recall": recall_score(y_test, y_pred),
                f"{name}_f1": f1_score(y_test, y_pred),
                f"{name}_roc_auc": roc_auc_score(y_test, y_prob)
            })

            run_ids[name] = run.info.run_id

    return run_ids

            
def run_pipeline(selected_features: list, target_col: str, experiment_name: str = "HIV_AIDS_Clinical_Outcomes", test_size: float = 0.2,
                random_state: int = 42, stratify: bool = False, poly_interaction: bool = False, top_k_features: int = 50):
    
    df = load_data()

    X_train, X_test, y_train, y_test = create_x_y(
        df, selected_features, target_col,
        test_size=test_size, random_state=random_state, stratify=stratify
    )

    if poly_interaction or top_k_features:
        X_train, X_test = poly_transform(
            X_train, X_test, selected_features, y_train,
            interaction_only=poly_interaction, k=top_k_features
        )

    run_ids = train_models(X_train, X_test, y_train, y_test, experiment_name=experiment_name)

    return run_ids





@click.command()
@click.option('--features', '-f', multiple=True, required=True, help="Feature column names")
@click.option('--target', '-t', required=True, help="Target column name")
@click.option('--experiment', '-e', default="HIV_AIDS_Clinical_Outcomes", help="MLflow experiment name")
@click.option('--test-size', '-ts', default=0.2, type=float, help="Test set size")
@click.option('--random-state', '-rs', default=42, type=int, help="Random seed")
@click.option('--stratify', is_flag=True, help="Stratify split by target")
@click.option('--poly-interaction', is_flag=True, help="Apply polynomial feature interaction")
@click.option('--top-k', '-k', default=50, type=int, help="Select top k features after polynomial transformation")
def main(features, target, experiment, test_size, random_state, stratify, poly_interaction, top_k):


    click.echo("Train a model to predict patient outcomes")

    run_ids = run_pipeline(selected_features=list(features), target_col=target, experiment_name=experiment,
                           test_size=test_size, random_state=random_state, stratify=stratify, poly_interaction=poly_interaction,
                           top_k_features=top_k)

    click.echo("Pipeline completed. MLflow run IDs:")

    for model_name, run_id in run_ids.items():
        click.echo(f"{model_name}: {run_id}")
    
    with open("run_id.txt", "w") as f:
        json.dump(run_ids, f, indent=4)


if __name__ == "__main__":
    main()
