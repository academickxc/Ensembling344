import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from preprocessing import (
    CONTINUOUS,
    SHARED_METRIC,
    TIME_SERIES_CV,
    encode_categorical,
    load_train_data,
)

# additional preprocessing steps


# Multiply each one-hot hour indicator by workingday so Ridge can learn
# a different hourly demand pattern on working days
def add_interactions(X):
    X = X.copy()
    hour_columns = [col for col in X.columns if col.startswith("hr_")]
    for col in hour_columns:
        X[f"{col}_workingday"] = X[col] * X["workingday"]

    return X


def scale_continuous():
    return ColumnTransformer(
        transformers=[("scaler", StandardScaler(), CONTINUOUS)], remainder="passthrough"
    )


# # Define four ridge regression pipelines with different preprocessing techniques
def get_ridge_models():

    # Model 1: Baseline Ridge
    # One-hot encoding of non-binary categorical features only.
    ridge1 = Pipeline([("encoder", encode_categorical()), ("ridge", Ridge())])

    # Model 2: Scaled Ridge
    # One-hot encoding and standardization of continuous features
    # (temperature, humidity, and windspeed).
    ridge2 = Pipeline(
        [
            ("encoder", encode_categorical()),
            ("scaler", scale_continuous()),
            ("ridge", Ridge()),
        ]
    )

    # Model 3: Interaction Ridge
    # One-hot encoding and interaction features between hour and
    # working-day status to capture different hourly demand patterns.
    ridge3 = Pipeline(
        [
            ("encoder", encode_categorical()),
            ("interactions", FunctionTransformer(add_interactions)),
            ("ridge", Ridge()),
        ]
    )

    # Model 4: Combined Ridge
    # One-hot encoding, hour-workingday interaction features,
    # and standardization of continuous features.
    ridge4 = Pipeline(
        [
            ("encoder", encode_categorical()),
            ("interactions", FunctionTransformer(add_interactions)),
            ("scaler", scale_continuous()),
            ("ridge", Ridge()),
        ]
    )

    return {
        "Baseline Ridge": ridge1,
        "Scaled Ridge": ridge2,
        "Interaction Ridge": ridge3,
        "Combined Ridge": ridge4,
    }


# trains pipeline of [best] specified model
def train_ridge(X_tr, y_tr):

    # Best performing ridge model
    pipeline = get_ridge_models()["Interaction Ridge"]

    # Regularization parameters to evaluate
    param_grid = {"ridge__alpha": np.logspace(-8, 4, 25)}

    # Hyperparameter tuning using shared CV and metric
    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=TIME_SERIES_CV,
        scoring=SHARED_METRIC,
        n_jobs=-1,
        refit=True,
        error_score="raise",
    )

    # Fit model and determine optimal alpha
    grid_search.fit(X_tr, y_tr)

    return grid_search.best_estimator_


# compares the different ridge models, with their specific regulariation coefficient
def compare_ridge_models(X_tr, y_tr, plot=False):
    models = get_ridge_models()

    results = []
    trained_models = {}
    cv_results = {}

    for name, pipeline in models.items():
        search = train_ridge(pipeline, X_tr, y_tr)
        cv_results[name] = search.cv_results_

        results.append(
            {
                "Model": name,
                "Best Alpha": search.best_params_["ridge__alpha"],
                "CV RMSE": -search.best_score_,
            }
        )
        trained_models[name] = search.best_estimator_

    # plots the effect of regularization on each ridge model type
    if plot:
        plt.figure(figsize=(10, 6))

        for name, scores in cv_results.items():
            alphas = np.array(scores["param_ridge__alpha"], dtype=float)
            rmse = -scores["mean_test_score"]

            plt.semilogx(alphas, rmse, label=name)
            plt.legend()
            plt.grid(alpha=0.3)

        plt.xlabel("Alpha")
        plt.ylabel("Cross-Validation RMSE")
        plt.title("Effect of Regularization on Ridge Regression")
        plt.tight_layout()
        plt.show()

    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values("CV RMSE")

    best_name = results_df.iloc[0]["Model"]
    best_model = trained_models[best_name]

    return results_df, best_model


if __name__ == "__main__":
    X_tr, y_tr = load_train_data()

    results, best_ridge = compare_ridge_models(X_tr, y_tr, plot=True)

    print(results.to_string(index=False))
    print("\nBest Ridge Model:", results.iloc[0]["Model"])

    plt.figure(figsize=(9, 5))
    model_colors = {
        "Baseline Ridge": "tab:gray",
        "Scaled Ridge": "tab:blue",
        "Interaction Ridge": "tab:orange",
        "Combined Ridge": "tab:green",
    }
    bars = plt.bar(
        results["Model"],
        results["CV RMSE"],
        color=results["Model"].map(model_colors),
    )
    lowest_rmse = results["CV RMSE"].min()
    labels = [
        f"{rmse:.2f} (lowest)" if rmse == lowest_rmse else f"{rmse:.2f}"
        for rmse in results["CV RMSE"]
    ]
    plt.bar_label(bars, labels=labels, padding=3)
    plt.margins(y=0.15)
    plt.ylabel("Cross-Validation RMSE")
    plt.title("Ridge Regression Preprocessing Comparison")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.show()
