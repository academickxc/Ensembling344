import numpy as np


def learn_hourly_weights(validation, model_names):
    squared_errors = validation[model_names].sub(validation["actual"], axis=0) ** 2
    hourly_rmse = np.sqrt(squared_errors.groupby(validation["hr"]).mean())
    inverse_rmse = 1 / hourly_rmse.clip(lower=1e-8)
    return inverse_rmse.div(inverse_rmse.sum(axis=1), axis=0)


def predict_hourly(hours, predictions, hourly_weights):
    # Use equal weights for hours absent from the calibration folds.
    row_weights = hourly_weights.reindex(hours).fillna(1 / predictions.shape[1])
    return (predictions * row_weights.to_numpy()).sum(axis=1)


# Combine fitted regressors using weights indexed by hour of day
class HourlyVotingRegressor:
    def __init__(self, estimators, hourly_weights):
        self.estimators = estimators
        self.hourly_weights = hourly_weights

    def predict(self, X):
        predictions = np.column_stack([
            self.estimators[name].predict(X) for name in self.hourly_weights.columns
        ])
        return predict_hourly(X["hr"], predictions, self.hourly_weights)
