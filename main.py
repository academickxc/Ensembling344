import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import StackingRegressor, VotingRegressor

from evaluation import eval_model
from preprocessing import load_train_data

X_tr, y_tr = load_train_data()

# Tuned fitted models
models = {
    "rf": function,
    "knn": function,
    "ridge": function,
    "grad": function,
    "baseline": DummyRegressor(),
}

# Evaluate each model, equivalently, in isolation.
for model in models.values():
    eval_model(model, X_tr, y_tr)

# Conjur up ensembles
ensembles = {
    "vote": VotingRegressor(estimators=list(models.items()), n_jobs=-1),
    "dvote": VotingRegressor(
        estimators=list(models.items()), weights=np.ones(4), n_jobs=-1
    ),
    # and others
}

# Evalute each ensemble, equivalenty, in isolation.


# Finalize and benchmark winner on test data.
