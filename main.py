import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import VotingRegressor
from sklearn.metrics import root_mean_squared_error

from evaluation import eval_model
from gradboost import train_gb
from knn import train_knn
from preprocessing import load_test_data, load_train_data
from randomforest import train_rf
from ridge import compare_ridge_models

X_tr, y_tr = load_train_data()

ridge_results, best_ridge = compare_ridge_models(X_tr, y_tr)

# Tuned fitted models
models = {
    "rf": train_rf(X_tr, y_tr),
    "knn": train_knn(X_tr, y_tr),
    "ridge": best_ridge,
    "grad": train_gb(X_tr, y_tr), # to be implemented
}

# Determine baselines
baselines = {"baseline": DummyRegressor().fit(X_tr, y_tr)}


eval_scores = {}
# Evaluate the 4 individual models and 1 baseline
for name, model in (baselines | models).items():
    eval_scores[name] = eval_model(model, X_tr, y_tr)

# Determine weights by inverse average eval test score of each model via vectorized reciprocal.
avg_eval_test_scores = np.array(
    [np.mean(eval_scores[name]["test_score"]) for name in models]
)
inv = 1 / avg_eval_test_scores
weights = inv / np.sum(inv)

ensembles = {
    "vote": VotingRegressor(estimators=list(models.items()), n_jobs=-1).fit(X_tr, y_tr),
    "dvote": VotingRegressor(
        estimators=list(models.items()), weights=weights, n_jobs=-1
    ).fit(X_tr, y_tr),
}

# Evaluate the 2 ensembles and add scores to eval_scores
for name, ensemble in ensembles.items():
    eval_scores[name] = eval_model(ensemble, X_tr, y_tr)

# Convert negative RMSE -> RMSE for consistent comparison and interpretation
for name, model in (baselines | models | ensembles).items():
    eval_scores[name]["test_score"] = -np.array(eval_scores[name]["test_score"])
    eval_scores[name]["train_score"] = -np.array(eval_scores[name]["train_score"])


# Load test data
X_te, y_te = load_test_data()

# # Test each of the 7 estimators.
# test_scores = {}
# for name, estimator in (baselines | models | ensembles).items():
#     test_scores[name] = root_mean_squared_error(y_te, estimator.predict(X_te))

# All discussion and analysis to be based on eval_scores.
# test_scores to simply be reported.

for name, model in (baselines | models | ensembles).items():
    print(f'test_score {name}: {np.mean(eval_scores[name]["test_score"])}')
    print(f'train_score {name}: {np.mean(eval_scores[name]["train_score"])}')
