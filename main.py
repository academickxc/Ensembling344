import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import StackingRegressor, VotingRegressor

from evaluation import eval_model
from preprocessing import load_train_data

X_tr, y_tr = load_train_data()

from randomforest import train_rf
from knn import train_knn
# from ridge import train_ridge
# from grad import train_grad

# Tuned fitted models
models = {
    "rf": train_rf(X_tr, y_tr),
    "knn": train_knn(X_tr, y_tr),
    "ridge": train_ridge(X_tr, y_tr), # to be implemented
    "grad": train_grad(X_tr, y_tr), # to be implemented
    "baseline": DummyRegressor(),
}

# Conjur up ensembles
ensembles = {
    "vote": VotingRegressor(estimators=list(models.items()), n_jobs=-1),
    "dvote": VotingRegressor(
        estimators=list(models.items()), weights=np.ones(4), n_jobs=-1
    ),
    # and others
}

# Evaluate each of 7 estimators - 4 individual models, 1 baseline, and 2 ensembles.
eval_scores = {}
for name, estimator in (models | ensembles).items():
    eval_scores[name] = eval_model(model, X_tr, y_tr)


# Test each of the 7 estimators.
test_scores = {}
for name, estimator in (models | ensembles).items():
    test_scores[name] = estimator.score(X_te, y_te)

# Finalize and benchmark winner on test data.
