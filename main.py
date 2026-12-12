from textwrap import fill

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.ensemble import VotingRegressor
from sklearn.metrics import root_mean_squared_error

from evaluation import eval_model
from gradboost import train_gb
from hourly_voting import HourlyVotingRegressor, learn_hourly_weights, predict_hourly
from knn import train_knn
from preprocessing import TIME_SERIES_CV, load_test_data, load_timestamps, load_train_data
from previous_day_baseline import previous_day_predictions
from randomforest import train_rf
from ridge import compare_ridge_models


X_tr, y_tr = load_train_data()

ridge_results, best_ridge = compare_ridge_models(X_tr, y_tr)

# Tuned fitted models
models = {
    "rf": train_rf(X_tr, y_tr),
    "knn": train_knn(X_tr, y_tr),
    "ridge": best_ridge,
    "grad": train_gb(X_tr, y_tr),
}

# Report the selected tuning parameters from the models used in this run.
tuned_parameters = {
    "rf": ("n_estimators", "max_depth", "min_samples_leaf", "max_features"),
    "knn": ("knn__n_neighbors", "knn__p"),
    "ridge": ("ridge__alpha",),
    "grad": ("loss", "learning_rate", "max_iter", "max_leaf_nodes"),
}
model_labels = {
    "rf": "Random Forest",
    "knn": "KNN",
    "ridge": ridge_results.iloc[0]["Model"],
    "grad": "Gradient Boosting",
}
parameter_rows = []
for name, model in models.items():
    params = model.get_params()
    selected = [
        f"{key.split('__')[-1]}={params[key]}" for key in tuned_parameters[name]
    ]
    parameter_rows.append({
        "Model": model_labels[name],
        "Selected hyperparameters": ", ".join(selected),
    })

print("\nBase model hyperparameters")
table_data = pd.DataFrame(parameter_rows)
print(table_data.to_string(index=False))

table_data["Selected hyperparameters"] = table_data["Selected hyperparameters"].map(
    lambda value: fill(value, width=52)
)
params_fig, params_ax = plt.subplots(figsize=(10, 3))
params_ax.axis("off")
params_table = params_ax.table(
    cellText=table_data.values,
    colLabels=table_data.columns,
    colWidths=[0.28, 0.72],
    cellLoc="left",
    colLoc="left",
    loc="center",
)
params_table.auto_set_font_size(False)
params_table.set_fontsize(11)
params_table.scale(1, 2.5)
for column in range(len(table_data.columns)):
    params_table[0, column].set_facecolor("#e8eff7")
    params_table[0, column].set_text_props(weight="bold")
params_fig.savefig("best_model_parameters.png", dpi=300, bbox_inches="tight")

eval_scores = {}
# Evaluate the four individual models.
for name, model in models.items():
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
for name in models | ensembles:
    eval_scores[name]["test_score"] = -np.array(eval_scores[name]["test_score"])
    eval_scores[name]["train_score"] = -np.array(eval_scores[name]["train_score"])

# Score the previous-day baseline on the same validation folds.
timestamps = load_timestamps()
train_lag = previous_day_predictions(y_tr, timestamps)
baseline_cv_rmse = []
for fit_idx, val_idx in TIME_SERIES_CV.split(X_tr):
    fallback = y_tr.iloc[fit_idx].mean()
    predictions = train_lag.iloc[val_idx].fillna(fallback)
    baseline_cv_rmse.append(root_mean_squared_error(y_tr.iloc[val_idx], predictions))

baseline_name = "previous_day"
eval_scores[baseline_name] = {"test_score": np.array(baseline_cv_rmse)}

# Learn hourly weights from out-of-fold predictions.
base_model_names = list(models)
hourly_name = "hourly_vote"
validation_folds = []
hourly_cv_rmse = []
for fit_idx, val_idx in TIME_SERIES_CV.split(X_tr):
    X_fit, X_val = X_tr.iloc[fit_idx], X_tr.iloc[val_idx]
    y_fit, y_val = y_tr.iloc[fit_idx], y_tr.iloc[val_idx]
    fold = pd.DataFrame({"hr": X_val["hr"].to_numpy(), "actual": y_val.to_numpy()})
    for name, model in models.items():
        fold[name] = clone(model).fit(X_fit, y_fit).predict(X_val)

    # Score each fold using weights learned only from earlier folds.
    if validation_folds:
        fold_weights = learn_hourly_weights(
            pd.concat(validation_folds, ignore_index=True), base_model_names
        )
        predictions = predict_hourly(
            fold["hr"], fold[base_model_names].to_numpy(), fold_weights
        )
        hourly_cv_rmse.append(root_mean_squared_error(y_val, predictions))
    validation_folds.append(fold)

eval_scores[hourly_name] = {"test_score": np.array(hourly_cv_rmse)}
hourly_weights = learn_hourly_weights(
    pd.concat(validation_folds, ignore_index=True), base_model_names
)
ensembles[hourly_name] = HourlyVotingRegressor(models, hourly_weights)


# Load test data
X_te, y_te = load_test_data()

# Test the individual models and ensembles.
test_scores = {}
test_predictions = {}
for name, estimator in (models | ensembles).items():
    predictions = estimator.predict(X_te)
    test_predictions[name] = predictions
    test_scores[name] = root_mean_squared_error(y_te, predictions)

# In rolling evaluation, prior-day counts become available during the test period.
all_lags = previous_day_predictions(pd.concat([y_tr, y_te]), timestamps)
predictions = all_lags.loc[y_te.index].fillna(y_tr.mean())
test_predictions[baseline_name] = predictions.to_numpy()
test_scores[baseline_name] = root_mean_squared_error(y_te, predictions)



# Plot actual and predicted demand for the first 168 observations
n_hours = 168
hours = np.arange(n_hours)

plt.figure(figsize=(16, 6))

# Ground truth
plt.plot(
    hours,
    y_te.to_numpy()[:n_hours],
    label="Actual Demand",
    color="black",
    linewidth=2.5
)

# Predictions from all models
for name, predictions in test_predictions.items():
    plt.plot(
        hours,
        predictions[:n_hours],
        label=name,
        alpha=0.8
    )
plt.xlabel("Hourly Observation in Test Set")
plt.ylabel("Bike Rental Count")
plt.title("Actual vs. Predicted Bike-Sharing Demand")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()



# Individual model predictions over the first 168 observations
n_hours = 168
hours = np.arange(n_hours)

fig, axes = plt.subplots(
    4, 2,
    figsize=(16, 12),
    sharex=True,
    sharey=True
)

axes = axes.flatten()

for ax, (name, predictions) in zip(
    axes, test_predictions.items()
):
    ax.plot(
        hours,
        y_te.to_numpy()[:n_hours],
        color="black",
        label="Actual Demand",
        linewidth=1.5
    )
    ax.plot(
        hours,
        predictions[:n_hours],
        color="tab:orange",
        label="Predicted Demand"
    )
    ax.set_title(
        f"{name.upper()} | Test RMSE: {test_scores[name]:.2f}"
    )
    ax.grid(alpha=0.3)
    ax.legend()

fig.supxlabel("Hourly Observation in Test Set")
fig.supylabel("Bike Rental Count")
fig.suptitle(
    "Time-Series Forecasting Performance by Model",
    fontsize=16
)
plt.tight_layout()
plt.show()



# Compare scores on the same validation folds used by hourly voting.
model_names = list(test_scores.keys())

cv_rmse = [
    np.mean(eval_scores[name]["test_score"][-len(hourly_cv_rmse):])
    for name in model_names
]
test_rmse = [
    test_scores[name]
    for name in model_names
]

# Set bar positions and width
x = np.arange(len(model_names))
width = 0.35

plt.figure(figsize=(13, 6))

# Plot CV and test RMSE side by side
cv_bars = plt.bar(
    x - width / 2,
    cv_rmse,
    width,
    label="CV RMSE",
    color="tab:blue"
)

test_bars = plt.bar(
    x + width / 2,
    test_rmse,
    width,
    label="Test RMSE",
    color="tab:orange"
)

# Display RMSE values above each bar
plt.bar_label(cv_bars, fmt="%.2f", padding=3)
plt.bar_label(test_bars, fmt="%.2f", padding=3)
plt.xticks(x, model_names)
plt.xlabel("Model")
plt.ylabel("RMSE")
plt.title("Cross-Validation vs. Test RMSE Across All Models")
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.margins(y=0.15)
plt.tight_layout()
plt.show()
