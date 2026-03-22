from xmlrpc.client import boolean

from sklearn.feature_selection import SelectKBest, f_classif, SelectFromModel, chi2
from sklearn.model_selection import train_test_split, GridSearchCV
from imblearn.over_sampling import SMOTENC, SMOTE
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, recall_score, precision_score,
                             f1_score, roc_auc_score, precision_recall_curve)
import pandas as pd
import numpy as np




# creating selector Function

def select_features(df, target_col, k=None, score_func=None, model=None, threshold="median"):
    """Feature selection using either statistical or model-based approach"""

    X = df.drop(columns=[target_col])
    y = df[target_col]

    # 🔹 Model-based selection
    if model is not None:
        selector = SelectFromModel(model, threshold=threshold)
        selector.fit(X, y)

    # 🔹 Statistical selection
    elif score_func is not None and k is not None:
        selector = SelectKBest(score_func=score_func, k=k)
        selector.fit(X, y)

    else:
        raise ValueError("Provide either model OR (score_func and k)")

    selected_features = X.columns[selector.get_support()]
    return list(selected_features)



## Data preparation Function

def prepare_data(df, selected_features, target_col):
    """This function loads, balances number of class labels and features,
        and returned scaled features   
    """

    x_features = df[selected_features]
    y = df[target_col]

    # binary column indices for SMOTENC
    binary_indices = [
        i for i, col in enumerate(x_features.columns)
        if x_features[col].nunique() == 2
    ]

    X_train, X_test, y_train, y_test = train_test_split(
        x_features, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    if binary_indices:
        sm = SMOTENC(categorical_features=binary_indices, random_state=42)
    else:
        sm = SMOTE(random_state=42)

    X_train_res, y_train_res = sm.fit_resample(X_train, y_train)

    
    scaler = StandardScaler()

    X_train_res = scaler.fit_transform(X_train_res)
    X_test = scaler.transform(X_test)
    


    return X_train_res, X_test, y_train_res, y_test



### threshold optimizer



def find_best_threshold(y_test, y_prob, metric="f1"):

    precision, recall, thresholds = precision_recall_curve(y_test, y_prob)

    f1_scores = (2 * precision * recall) / (precision + recall + 1e-10) #tiny epsilon number added to avoid zero division

    best_idx = np.argmax(f1_scores),
    best_t = thresholds[best_idx]
    best_score= f1_scores[best_idx]

    return round(best_t, 4), round(best_score, 4)

### Model training Function

def train_models(X_train, X_test, y_train, y_test, models, params, k):
    """This function trains different model and stores model results for k
        features and returns a list of each model and performance    
    """
    rows = []

    for name, model in models.items():

        pipeline = Pipeline([("model", model)])

        grid = GridSearchCV(
            pipeline,
            param_grid=params[name],
            cv=5,
            scoring="roc_auc",
            n_jobs=-1
        )

        grid.fit(X_train, y_train)

        # probability scores
        if hasattr(grid.best_estimator_, "predict_proba"):
            y_prob = grid.predict_proba(X_test)[:, 1]
        else:
            y_prob = grid.decision_function(X_test)

        # find best threshold
        best_t, _ = find_best_threshold(y_test, y_prob, metric="f1")

        # apply best threshold
        y_pred = (y_prob >= best_t).astype(int)

        row = {
            "k_features": k,
            "model": name,
            "best_params": grid.best_params_,
            "best_threshold": best_t,
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred),
            "recall": recall_score(y_test, y_pred),
            "f1_score": f1_score(y_test, y_pred),
            "roc_auc": roc_auc_score(y_test, y_prob)
        }

        rows.append(row)

    return rows


## compute and save result function


def compute_results(k_values: list, df, target, models, params):
    """This compute and save results to a csv file"""


    experiment_results = []

    for k in k_values:
        selected_features = select_features(df, target_col=target, k=k)

        X_train, X_test, y_train, y_test = prepare_data(df,
                                                         selected_features, target_col=target)
        
        rows = train_models(X_train, X_test, y_train, y_test, models, params, k)

        experiment_results.extend(rows)

    
    results_df = pd.DataFrame(experiment_results)
    results_df.to_csv("model_k_features_analysis.csv", index=False)
    return results_df



## metrics function 

def compute_metrics(model, X_test, y_test, threshold=None):
    """Compute metrics with optional threshold tuning"""

    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
    else:
        y_prob = model.decision_function(X_test)

    # auto threshold if not providedz
    if threshold is None:
        threshold, _ = find_best_threshold(y_test, y_prob)

    y_pred = (y_prob >= threshold).astype(int)

    return {
        "threshold": threshold,
        "accuracy": accuracy_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob),
        "f1_score": f1_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred)
    }


