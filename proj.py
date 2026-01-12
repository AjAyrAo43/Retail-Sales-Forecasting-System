import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import GridSearchCV, ShuffleSplit, train_test_split
from sklearn.metrics import make_scorer, accuracy_score, r2_score, mean_absolute_error, mean_squared_error
from sklearn.tree import DecisionTreeRegressor
# import missingno as msno
import matplotlib.pyplot as plt

# Load data
train_df = pd.read_csv('train.csv', low_memory=False)
test_df = pd.read_csv('test.csv')
store_df = pd.read_csv('store.csv')

# Display basic info
print("train_df head:")
print(train_df.head())
print("\ntest_df head:")
print(test_df.head())
print("\nstore_df head:")
print(store_df.head())

print("\ntrain_df info:")
train_df.info()
print("\ntest_df info:")
test_df.info()
print("\nstore_df info:")
store_df.info()

print("\ntrain_df descriptive statistics:")
print(train_df.describe())
print("\ntest_df descriptive statistics:")
print(test_df.describe())
print("\nstore_df descriptive statistics:")
print(store_df.describe())

# Filter training data
train = train_df.loc[train_df.Open != 0]
train = train_df.loc[train_df.Sales > 0].reset_index(drop=True)

# Check for null values
print("\nNull values in train:")
print(train.isnull().sum())

# Visualize missing data
# msno.matrix(store_df)
# plt.show()

# Handle missing values
test_df.fillna(1, inplace=True)
store_df.CompetitionDistance = store_df.CompetitionDistance.fillna(
    store_df.CompetitionDistance.median()
)
store_df.fillna(0, inplace=True)

# Merge dataframes
train = pd.merge(train_df, store_df, on='Store')
test = pd.merge(test_df, store_df, on='Store')


def build_features(features, data):
    """
    Build feature columns for Rossmann dataset.
    Modifies `data` in-place and appends feature names to `features`.
    """
    base_features = [
        'Store', 'CompetitionDistance',
        'CompetitionOpenSinceMonth', 'CompetitionOpenSinceYear',
        'Promo', 'Promo2', 'Promo2SinceWeek', 'Promo2SinceYear',
        'StateHoliday', 'SchoolHoliday',
        'StoreType', 'Assortment'
    ]
    features.extend(base_features)

    # Extract date features
    data['Year'] = data['Date'].dt.year
    data['Month'] = data['Date'].dt.month
    data['Day'] = data['Date'].dt.day
    data['DayOfWeek'] = data['Date'].dt.dayofweek
    data['WeekOfYear'] = data['Date'].dt.isocalendar().week.astype(int)

    date_features = ['Year', 'Month', 'Day', 'DayOfWeek', 'WeekOfYear']
    features.extend(date_features)

    # Competition and promo features
    data['CompetitionOpen'] = (
        12 * (data['Year'] - data['CompetitionOpenSinceYear']) +
        (data['Month'] - data['CompetitionOpenSinceMonth'])
    )

    data['PromoOpen'] = (
        12 * (data['Year'] - data['Promo2SinceYear']) +
        (data['WeekOfYear'] - data['Promo2SinceWeek']) / 4.0
    )

    data['CompetitionOpen'] = data['CompetitionOpen'].clip(lower=0).fillna(0)
    data['PromoOpen'] = data['PromoOpen'].clip(lower=0).fillna(0)

    features.extend(['CompetitionOpen', 'PromoOpen'])

    # Promo month feature
    features.append('IsPromoMonth')

    month_map = {
        1: 'Jan', 2: 'Feb', 3: 'Mar', 4: 'Apr',
        5: 'May', 6: 'Jun', 7: 'Jul', 8: 'Aug',
        9: 'Sept', 10: 'Oct', 11: 'Nov', 12: 'Dec'
    }

    data['MonthStr'] = data['Month'].map(month_map)
    data['PromoInterval'] = data['PromoInterval'].fillna('')
    data['IsPromoMonth'] = 0

    for interval in data['PromoInterval'].unique():
        if interval:
            promo_months = interval.split(',')
            mask = (data['PromoInterval'] == interval) & (data['MonthStr'].isin(promo_months))
            data.loc[mask, 'IsPromoMonth'] = 1

    # Encode categorical variables
    cat_mappings = {
        'StoreType': {'a': 1, 'b': 2, 'c': 3, 'd': 4},
        'Assortment': {'a': 1, 'b': 2, 'c': 3},
        'StateHoliday': {'0': 0, 'a': 1, 'b': 2, 'c': 3}
    }

    for col, mapping in cat_mappings.items():
        data[col] = data[col].astype(str).map(mapping).fillna(0).astype(int)

    return data, features


# Convert dates
train.Date = pd.to_datetime(train.Date, errors='coerce')
test.Date = pd.to_datetime(test.Date, errors='coerce')

# Build features
features = []
build_features(features, train)
build_features([], test)

print("\nFeatures:", features)
print("\ntrain.head():")
print(train.head())
print("\ntest.head():")
print(test.head())


# Evaluation metrics
def compute_weights(y):
    """
    Compute weights for RMSPE.
    w_i = 1 / y_i^2   if y_i != 0
          0          otherwise
    """
    y = np.asarray(y)
    w = np.zeros_like(y, dtype=float)
    mask = y != 0
    w[mask] = 1.0 / (y[mask] ** 2)
    return w


def rmspe(y_true, y_pred):
    """Root Mean Square Percentage Error"""
    w = compute_weights(y_true)
    return np.sqrt(np.mean(w * (y_true - y_pred) ** 2))


def rmspe_xgb(y_pred, dtrain):
    """RMSPE evaluation metric for XGBoost (when target is log-transformed)"""
    y_true = dtrain.get_label()
    y_true = np.expm1(y_true)
    y_pred = np.expm1(y_pred)
    w = compute_weights(y_true)
    score = np.sqrt(np.mean(w * (y_true - y_pred) ** 2))
    return 'rmspe', score


def neg_rmspe(y_true, y_pred):
    """Negative RMSPE (for optimizers that minimize)"""
    y_true = np.expm1(y_true)
    y_pred = np.expm1(y_pred)
    w = compute_weights(y_true)
    return -np.sqrt(np.mean(w * (y_true - y_pred) ** 2))


def print_regression_metrics(y_true, y_pred, model_name="Model"):
    """Print comprehensive regression metrics"""
    print(f"\n{'='*60}")
    print(f"{model_name} - Evaluation Metrics")
    print(f"{'='*60}")

    # R2 Score
    r2 = r2_score(y_true, y_pred)
    print(f"R² Score: {r2:.6f}")

    # RMSPE (custom metric)
    rmspe_score = rmspe(y_true, y_pred)
    print(f"RMSPE: {rmspe_score:.6f}")

    # RMSE
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    print(f"RMSE: {rmse:.2f}")

    # MAE
    mae = mean_absolute_error(y_true, y_pred)
    print(f"MAE: {mae:.2f}")

    # MAPE (Mean Absolute Percentage Error)
    mask = y_true != 0
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    print(f"MAPE: {mape:.2f}%")

    print(f"{'='*60}\n")


# Decision Tree with GridSearch
print("\n=== Training Decision Tree with GridSearchCV ===")
regressor = DecisionTreeRegressor(random_state=2)

cv_sets = ShuffleSplit(n_splits=5, test_size=0.2, random_state=2)

params = {
    'max_depth': [None, 10, 20],
    'min_samples_split': [2, 10],
    'min_samples_leaf': [1, 5]
}



scoring_fnc = make_scorer(neg_rmspe, greater_is_better=True)

# Split data for evaluation
X_train_dt, X_valid_dt, y_train_dt, y_valid_dt = train_test_split(
    train[features],
    train['Sales'],
    test_size=0.2,
    random_state=2
)

grid = GridSearchCV(
    estimator=regressor,
    param_grid=params,
    scoring=scoring_fnc,
    cv=cv_sets,
    n_jobs=-1
)

grid.fit(X_train_dt, np.log1p(y_train_dt))
DTR = grid.best_estimator_

print("\nBest Decision Tree Parameters:")
print(DTR.get_params())

# Evaluate Decision Tree on validation set
y_pred_dt_log = DTR.predict(X_valid_dt)
y_pred_dt = np.expm1(y_pred_dt_log)
y_pred_dt[y_pred_dt < 0] = 0

print_regression_metrics(y_valid_dt.values, y_pred_dt, "Decision Tree")

# Save Decision Tree predictions
submission = pd.DataFrame({
    "Id": test["Id"],
    "Sales": np.expm1(DTR.predict(test[features]))
})
submission.to_csv("benchmark.csv", index=False)
print("Decision Tree predictions saved to benchmark.csv")

# XGBoost
# =======================
# Optimized XGBoost
# =======================

print("\n=== Training Optimized XGBoost ===")

params_xgb = {
    'objective': 'reg:squarederror',   # FIXED (was deprecated)
    'eval_metric': 'rmse',

    'eta': 0.05,                       # faster & stable learning
    'max_depth': 6,                    # prevents overfitting
    'min_child_weight': 5,

    'subsample': 0.8,
    'colsample_bytree': 0.8,

    'gamma': 0.1,                      # split regularization
    'reg_alpha': 0.1,                  # L1
    'reg_lambda': 1.0,                 # L2

    'seed': 42,
    'verbosity': 0
}

# Train/validation split
X_train, X_valid = train_test_split(
    train,
    test_size=0.2,
    random_state=42
)

# DMatrix
dtrain = xgb.DMatrix(
    X_train[features],
    label=np.log1p(X_train['Sales'])
)

dvalid = xgb.DMatrix(
    X_valid[features],
    label=np.log1p(X_valid['Sales'])
)

dtest = xgb.DMatrix(test[features])

watchlist = [(dtrain, 'train'), (dvalid, 'eval')]

# Train model
gbm = xgb.train(
    params=params_xgb,
    dtrain=dtrain,
    num_boost_round=2000,
    evals=watchlist,
    early_stopping_rounds=100,
    verbose_eval=100
)

print(f"\nBest iteration: {gbm.best_iteration}")
print(f"Best RMSE: {gbm.best_score}")

# Validation predictions
valid_log_preds = gbm.predict(
    dvalid,
    iteration_range=(0, gbm.best_iteration + 1)
)

valid_preds = np.expm1(valid_log_preds)
valid_preds = np.maximum(valid_preds, 0)

print_regression_metrics(
    X_valid['Sales'].values,
    valid_preds,
    "Optimized XGBoost"
)

# Test predictions
test_log_preds = gbm.predict(
    dtest,
    iteration_range=(0, gbm.best_iteration + 1)
)

test_preds = np.expm1(test_log_preds)
test_preds = np.maximum(test_preds, 0)

submission_xgb = pd.DataFrame({
    "Id": test["Id"],
    "Sales": test_preds
})

submission_xgb.to_csv("xgboost_optimized.csv", index=False)
print("\nOptimized XGBoost predictions saved to xgboost_optimized.csv")


# Compare models
print("\n" + "="*60)
print("MODEL COMPARISON SUMMARY")
print("="*60)
print("\nDecision Tree Validation Performance:")
print(f"  R² Score: {r2_score(y_valid_dt.values, y_pred_dt):.6f}")
print(f"  RMSPE: {rmspe(y_valid_dt.values, y_pred_dt):.6f}")

print("\nXGBoost Validation Performance:")
print(f"  R² Score: {r2_score(X_valid['Sales'].values, valid_preds):.6f}")
print(f"  RMSPE: {rmspe(X_valid['Sales'].values, valid_preds):.6f}")

print("\n=== Training Complete ===")


import joblib

joblib.dump(DTR, "decision_tree.pkl")
gbm.save_model("xgboost.json")
