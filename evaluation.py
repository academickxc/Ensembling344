from sklearn.model_selection import cross_validate

from preprocessing import SHARED_METRIC, TIME_SERIES_CV


def eval_model(model, X_tr, y_tr):
    scores = cross_validate(
        model,
        X_tr,
        y_tr,
        scoring=SHARED_METRIC,
        cv=TIME_SERIES_CV,
        n_jobs=-1,
        return_train_score=True,
    )
    return scores
