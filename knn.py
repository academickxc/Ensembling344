from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline

from preprocessing import SHARED_METRIC, TIME_SERIES_CV, encode_categorical


def train_knn(X_tr, y_tr):

    # Tunes hyperparameters to determine number of neighbors and type of distance
    # 9 * 2 = 18 different combinations
    param_grid = {
        "knn__n_neighbors": [3, 5, 7, 9, 10, 15, 20, 30, 50],
        "knn__p": [1, 2],
    }

    # Creates pipeline, to encode categorical and scale continuous features
    knn_pipeline = Pipeline(
        [## ("encode_and_scale", 
          ## encode_categorical()), 
          ("knn", KNeighborsRegressor())]
    )

    search = GridSearchCV(
        knn_pipeline,
        param_grid,
        cv=TIME_SERIES_CV,
        scoring=SHARED_METRIC,
        n_jobs=-1,
    )

    search.fit(X_tr, y_tr)

    return search.best_estimator_
