"""
Resampling, Model Selection and Regularization with Scikit-Learn

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - load_data
import pandas as pd
from sklearn.datasets import load_diabetes

def load_data():
    # TODO: load_diabetes(as_frame=True); return (X DataFrame, y Series)
    diabetes_df = load_diabetes(as_frame = True)
    X = diabetes_df.data
    y = diabetes_df.target
    return X,y

def describe_data(X, y):
    # TODO: {'n', 'p', 'features', 'y_mean' rounded to 2}
    n, p = X.shape
    y_mean = round(np.mean(y),2)
    columns = X.columns.to_list()

    return {
        'n': n,
        'p': p,
        'features': columns,
        'y_mean': y_mean
    }

# Step 2 - train_test
from sklearn.model_selection import train_test_split

def train_test(X, y, test_size=0.25, random_state=0):
    # TODO: train_test_split; return (X_train, X_test, y_train, y_test)
    X_train,X_test,y_train,y_test = train_test_split(X,y,test_size = test_size,random_state = random_state)

    return X_train,X_test,y_train,y_test

# Step 3 - validation_set_curve
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

def poly_model(degree):
    # TODO: PolynomialFeatures(degree) -> LinearRegression
    PolynomialFeatures(degree = degree)
    return make_pipeline(
        PolynomialFeatures(degree = degree),
        LinearRegression()
    )
    

def validation_set_curve(X, y, feature, degrees, random_state):
    # TODO: 50/50 split of X[[feature]]; {degree: validation MSE rounded to 1 decimal}
    X_train, X_test, y_train, y_test = train_test_split(
    X[[feature]],y,test_size=0.5,random_state=random_state)

    results = {}
    for degree in degrees:
        model = poly_model(degree)
        model.fit(X_train,y_train)
        predictions = model.predict(X_test)
        mse = mean_squared_error(y_test,predictions)
        results[degree] = round(mse,1)
    
    return results


def curve_spread(X, y, feature, degrees, seeds):
    # TODO: per degree, max - min of the validation MSE across seeds, rounded to 1 decimal
    degree_results = {}

    for degree in degrees: 
        degree_results[degree] = []
        
    for seed in seeds:
        seed_results = validation_set_curve(X,y,feature,degrees,seed)

        for degree in degrees:
            mse = seed_results[degree]
            degree_results[degree].append(mse)

    spread = {}

    for degree in degrees:
        max_mse = max(degree_results[degree])
        min_mse = min(degree_results[degree])

        spread[degree] = round(max_mse - min_mse, 1)    


    return spread

# Step 4 - cv_mse
import numpy as np
from sklearn.model_selection import KFold, LeaveOneOut, cross_val_score

def cv_mse(estimator, X, y, k=5, random_state=0):
    # TODO: shuffled KFold; cross_val_score with neg MSE; return (mean, se) rounded to 2 decimals
    kf = KFold(n_splits = k, random_state = random_state, shuffle=True)
    model = estimator
    scores = cross_val_score(model, X,y,cv = kf, scoring = 'neg_mean_squared_error')
    mean_mse = round(-1 * scores.mean(),2)
    std_mse = round(scores.std(ddof = 1) / np.sqrt(k),2)
    return (mean_mse,std_mse)
    

def loocv_mse(estimator, X, y):
    # TODO: LeaveOneOut; mean squared error over held-out points, rounded to 2 decimals
    loo = LeaveOneOut()
    model = estimator
    scores = cross_val_score(model,X,y,cv = loo,scoring = 'neg_mean_squared_error')
    mean_mse = round(-1 * scores.mean(),2)
    return mean_mse

# Step 5 - cv_spread_by_k
import numpy as np

def cv_spread_by_k(estimator, X, y, ks, seeds):
    # TODO: {k: (mean of cv estimate over seeds, std ddof=1 over seeds)} rounded to 1 decimal
    results_dict = {}
    for k in ks:
        results_dict[k] = None
        mean_list = []
        for seed in seeds:
            mean,std = cv_mse(estimator,X,y,k,seed)
            mean_list.append(mean)
        
        mean = round(np.mean(mean_list), 1)
        std = round(np.std(mean_list, ddof=1), 1)
        results_dict[k] = (mean,std)
    
    return results_dict

def compare_with_loocv(estimator, X, y, ks, seeds):
    # TODO: {'loocv': loocv_mse(...), 'kfold': cv_spread_by_k(...)}
    loocv_result = loocv_mse(estimator, X, y)

    kfold_result = cv_spread_by_k(estimator, X, y, ks, seeds)

    return {
        'loocv': loocv_result,
        'kfold': kfold_result
    }

# Step 6 - bootstrap_coefficients
import numpy as np
from sklearn.linear_model import LinearRegression

def bootstrap_coefficients(X, y, n_boot=200, random_state=0):
    # TODO: rng.integers(0, n, n) per replicate; fit LinearRegression on the resample; (n_boot, p) coefs
    rng = np.random.default_rng(random_state)
    n,p = X.shape
    X = np.asarray(X)
    y = np.array(y)
    coefs = np.zeros((n_boot, p))

    for i in range(n_boot):
        indices = rng.integers(0,n,n)

        X_boot = X[indices]
        y_boot = y[indices]

        model = LinearRegression()
        model.fit(X_boot,y_boot)
        coefs[i] = model.coef_
    
    return coefs

def bootstrap_se(coefs):
    # TODO: std over replicates (ddof=1), rounded to 2 decimals
    return np.round(np.std(coefs,axis = 0 , ddof = 1),2)

def ols_standard_errors(X, y):
    # TODO: sqrt(sigma2 * diag((A^T A)^-1)) without the intercept entry, rounded to 2 decimals
    n, p = X.shape

    A = np.column_stack((np.ones(n), X))

    model = LinearRegression()
    model.fit(X, y)

    predictions = model.predict(X)
    residuals = y - predictions

    rss = np.sum(residuals**2)

    sigma = rss / (n - p - 1)

    matrix = np.linalg.inv(A.T @ A)

    se = np.sqrt(sigma * np.diag(matrix))

    return np.round(se[1:], 2)

# Step 7 - stepwise_path
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.linear_model import LinearRegression

def select_features(X, y, k, direction, cv):
    # TODO: SequentialFeatureSelector with neg MSE scoring; return the selected column names
    selector = SequentialFeatureSelector(
        LinearRegression(),
        n_features_to_select=k,
        direction=direction,
        cv=cv,
        scoring='neg_mean_squared_error'
    )

    selector.fit(X, y)

    results = selector.get_support()

    features = X.columns[results].tolist()
    return features

def stepwise_path(X, y, direction, cv):
    # TODO: {k: selected features} for k = 1..p-1, plus k = p -> all columns
    p = X.shape[1]

    results = {}

    for k in range(1, p):

        selected = select_features(X, y, k, direction, cv)

        results[k] = selected

    results[p] = X.columns.tolist()

    return results

# Step 8 - score_path (not yet solved)
# TODO: implement

# Step 9 - one_se_rule (not yet solved)
# TODO: implement

# Step 10 - ridge_path (not yet solved)
# TODO: implement

# Step 11 - cv_curve (not yet solved)
# TODO: implement

# Step 12 - lasso_path (not yet solved)
# TODO: implement

# Step 13 - pcr_model (not yet solved)
# TODO: implement

# Step 14 - pls_model (not yet solved)
# TODO: implement

# Step 15 - fit_all (not yet solved)
# TODO: implement

# Step 16 - test_report (not yet solved)
# TODO: implement

