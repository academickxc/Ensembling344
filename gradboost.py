import sys
from pathlib import Path

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GridSearchCV

# Shared harness lives in ../Git
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Git"))
from preprocessing import SHARED_METRIC, TIME_SERIES_CV  # noqa: E402


def tune_gb(X_tr, y_tr):
    """
    Finds best hyperparameters for gradient boosting and returns fitted search object.
    """
    search = GridSearchCV(
        HistGradientBoostingRegressor(early_stopping=False, random_state=11),
        param_grid={
            "loss": ["squared_error", "absolute_error", "poisson"],
            "learning_rate": [0.01, 0.03, 0.05, 0.1],
            "max_iter": [50, 100, 250, 1000],
            "min_samples_leaf": [1, 5, 20, 50],         #default is 20
            "max_leaf_nodes": [7, 15, 31, 63],
        },
        cv=TIME_SERIES_CV,
        scoring=SHARED_METRIC,
        n_jobs=-1,
        refit=True,
    )

    search.fit(X_tr, y_tr)

    return search


def train_gb(X_tr, y_tr):
    """
    Trains and returns best model as determined by HPT.
    """
    model = HistGradientBoostingRegressor(
        loss="poisson",
        learning_rate=0.05,
        max_iter=1000,
        min_samples_leaf=20,
        max_leaf_nodes=7,
        early_stopping=False,
        random_state=11,
    )
    model.fit(X_tr, y_tr)

    return model


# RESULTS of HPT (CV RMSE)
# best:    poisson, lr=0.1, max_iter=300, max_leaf_nodes=15 -> 65.38
# default: squared_error, lr=0.1, max_iter=100, max_leaf_nodes=31 -> 74.37
