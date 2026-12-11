import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import StackingRegressor, VotingRegressor
from sklearn.metrics import root_mean_squared_error

from evaluation import eval_model
from preprocessing import load_train_data

X_tr, y_tr = load_train_data()

from randomforest import train_rf
from knn import train_knn
from ridge import compare_ridge_models
from gradboost import train_gb

ridge_results, best_ridge = compare_ridge_models(X_tr, y_tr)

# Tuned fitted models
models = {
    "rf": train_rf(X_tr, y_tr),
    "knn": train_knn(X_tr, y_tr),
    "ridge": best_ridge,
    "grad": train_gb(X_tr, y_tr), # to be implemented
}

baselines = {
    "baseline": DummyRegressor().fit(X_tr, y_tr)
}

# Conjur up ensembles
ensembles = {
    "vote": VotingRegressor(estimators=list(models.items()), n_jobs=-1).fit(X_tr, y_tr),
    "dvote": VotingRegressor(estimators=list(models.items()), weights=np.ones(4), n_jobs=-1).fit(X_tr, y_tr),
    # and others
}

# Evaluate each of 7 estimators - 4 individual models, 1 baseline, and 2 ensembles.
eval_scores = {}
for name, estimator in (baselines | models | ensembles).items():
    eval_scores[name] = -1 * eval_model(estimator, X_tr, y_tr)


# Test each of the 7 estimators.
test_scores = {}
for name, estimator in (baselines | models | ensembles).items():
    test_scores[name] = estimator.score(X_te, y_te)

# Finalize and benchmark winner on test data. # Can make zero decisions based off these scores.
