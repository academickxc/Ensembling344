from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV

from preprocessing import SHARED_METRIC, TIME_SERIES_CV


def tune_rf(X_tr, y_tr):
    """
    Tunes notable parameters for random forest
    and returns fitted search object.
    """
    search = GridSearchCV(
        RandomForestRegressor(random_state=11),
        param_grid={
            "n_estimators": [10, 20, 50, 100, 300, 500, 1000],
            "max_depth": [8, 16, None],
            "min_samples_leaf": [1, 5, 50],
            "max_features": ["sqrt", 0.6, 1.0],
        },
        cv=TIME_SERIES_CV,
        scoring=SHARED_METRIC,
        n_jobs=-1,
        refit=True,
    )

    search.fit(X_tr, y_tr)

    return search


def train_rf(X_tr, y_tr):
    """
    Trains and returns best model as determined by HPT.
    Default turned out to be best.
    """

    # Fit model
    model = RandomForestRegressor(random_state=11)
    model.fit(X_tr, y_tr)

    return model


############################# NOTES ################################

# RandomForestRegressor() trained, tuned, evaluated.

# CHOOSING SCORING
# Realized (sklearn userguide) that GridSearchCV always optimizes for highest score, thus
# must use negative for error scores.
# F1, precision, recall are all for classification only. Don't apply here. Adjusted R2 is NA.
# Sklearn on strictly consistent scoring (scoring that can't be gamed, but only is good if forecaster actually predicts well)
# "Once a strictly consistent scoring function is chosen, it is best used for both: as loss function for model training and as metric/score in model evaluation and model comparison."
# Trees already optimize on MSE. Thus it makes perfect sense to use MSE/RMSE, results in same pick.
# R2 bad because = 1 - MSE/Var(y) and each fold in TimeSeriesSplit has own variance.
# Kaggle uses RMSLE, which reweights the hours. Consider using this after more research, as a reporting metric, not necessarily a score to optimize params over.

# DETERMINING PARAMETERS TO TUNE
# n_estimators
# max_depth and/or min_samples_leaf
# min_samples_split?
# max_features (11 features total so sqrt and log2 almost same, just do one)
# sqrt, None/1.0 (bagging),
# Leo Breiman - Three knobs: number of trees (n_estimators), strength (max_depth/min_samples_leaf/min_samples_split, just pick one), correlation (max_features, max_samples)
# Check for convergecne (100, 300) for n_estimators
# Was told not to tune max_samples

# RESULTS of HPT
# default values are best.

