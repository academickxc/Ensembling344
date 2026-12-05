from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import GridSearchCV

# from preprocessing import SHARED_METRIC, TIME_SERIES_CV

def tune_knn(X_tr, y_tr):

  # Tunes hyperparameters to determine number of neighbors and type of distance
  # 9 * 2 = 18 different combinations
  param_grid = {
      "n_neighbors": [3, 5, 7, 9, 10, 15, 20, 30, 50], 
      "p": [1, 2]
  }
  
  search = GridSearchCV(
      KNeighborsRegressor(), 
      param_grid, 
      cv=TIME_SERIES_CV, 
      scoring=SHARED_METRIC, 
      n_jobs=-1, 
  )

  search.fit(X_tr, y_tr)

  return search

def train_knn(X_tr, y_tr, best_params):
  model = KNeighborsRegressor(**best_params)
  model.fit(X_tr, y_tr)

  return model
