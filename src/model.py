"""Step 5 - machine learning: predict a fair rent, compare models, flag good deals / overpriced listings."""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_val_predict, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from .config import MODELS

NUM = ["BHK", "Size", "Bathroom", "floor_no", "total_floors", "floor_ratio", "lat", "lon",
       "cafes_1km", "supermarkets_1km", "parks_1km", "bus_stops_500m", "street_lamps_500m",
       "police_2km", "hospitals_2km", "metro_km", "hub_km", "safety_proxy"]
CAT = ["Furnishing Status", "Area Type", "Tenant Preferred"]
SEED = 42


def _prep(scale=False):
    steps = [("imp", SimpleImputer(strategy="median"))] + ([("sc", StandardScaler())] if scale else [])
    return ColumnTransformer([("num", Pipeline(steps), NUM),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])


def _candidates():
    return {
        "Baseline (median rent)": Pipeline([("p", _prep()), ("m", DummyRegressor(strategy="median"))]),
        "Ridge regression": Pipeline([("p", _prep(True)), ("m", RidgeCV(alphas=np.logspace(-2, 3, 20)))]),
        "Random Forest": Pipeline([("p", _prep()), ("m", RandomForestRegressor(
            n_estimators=400, min_samples_leaf=2, n_jobs=-1, random_state=SEED))]),
        "Gradient Boosting (tuned)": RandomizedSearchCV(
            Pipeline([("p", _prep()), ("m", HistGradientBoostingRegressor(random_state=SEED))]),
            {"m__learning_rate": [0.03, 0.05, 0.1], "m__max_depth": [None, 3, 5, 7],
             "m__max_iter": [200, 400, 600], "m__min_samples_leaf": [10, 20, 40],
             "m__l2_regularization": [0, 1, 5]},
            n_iter=12, cv=3, scoring="neg_root_mean_squared_error", random_state=SEED, n_jobs=-1),
    }


def metrics(y_true, y_pred):
    err = y_pred - y_true
    return {"MAE": float(np.mean(np.abs(err))), "MedianAE": float(np.median(np.abs(err))),
            "RMSE": float(np.sqrt(np.mean(err ** 2))),
            "R2": float(1 - np.sum(err ** 2) / np.sum((y_true - y_true.mean()) ** 2)),
            "MAPE_%": float(np.mean(np.abs(err) / y_true) * 100),
            "Within20%": float(np.mean(np.abs(err) / y_true <= 0.20) * 100)}


def deal_label(ratio):
    return np.where(ratio < 0.85, "Good deal", np.where(ratio > 1.15, "Overpriced", "Fair"))


def train(df: pd.DataFrame):
    """df = listings with geo features. Returns (scored_df, report). Saves model + report to /models."""
    X, y = df[NUM + CAT], np.log1p(df["Rent"])
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED)
    kf = KFold(5, shuffle=True, random_state=SEED)

    rows, fitted = [], {}
    for name, est in _candidates().items():
        cv_rmse = -cross_val_score(est, Xtr, ytr, cv=kf, scoring="neg_root_mean_squared_error").mean()
        est.fit(Xtr, ytr)
        m = metrics(np.expm1(yte).to_numpy(), np.expm1(est.predict(Xte)))
        rows.append({"model": name, "cv_rmse_log": round(float(cv_rmse), 4), **{k: round(v, 3) for k, v in m.items()}})
        fitted[name] = est
        print(f"  {name:28s} CV-RMSE(log)={cv_rmse:.3f}  test R2={m['R2']:.3f}  MAE=Rs{m['MAE']:,.0f}")
    comp = pd.DataFrame(rows)
    best = comp.loc[comp["cv_rmse_log"].idxmin(), "model"]
    best_est = fitted[best]
    best_est = best_est.best_estimator_ if hasattr(best_est, "best_estimator_") else best_est

    imp = permutation_importance(best_est, Xte, yte, n_repeats=15, random_state=SEED, scoring="neg_root_mean_squared_error")
    importance = (pd.DataFrame({"feature": NUM + CAT, "importance": imp.importances_mean})
                  .sort_values("importance", ascending=False).round(4))

    # Out-of-fold predictions: every listing is predicted by a model that never saw it -> honest deal flags
    oof = np.expm1(cross_val_predict(best_est, X, y, cv=kf))
    out = df.copy()
    out["fair_rent"] = oof.round(0)
    out["price_ratio"] = (out["Rent"] / out["fair_rent"]).round(3)
    out["deal"] = deal_label(out["price_ratio"])
    resid = np.log(out["Rent"]) - np.log(out["fair_rent"])

    best_est.fit(X, y)  # final model on all data for the predictor tab
    joblib.dump({"model": best_est, "num": NUM, "cat": CAT,
                 "interval_log": [float(resid.quantile(.1)), float(resid.quantile(.9))]}, MODELS / "rent_model.joblib")
    report = {"best_model": best, "n_train": len(Xtr), "n_test": len(Xte), "comparison": rows,
              "importance": importance.head(15).to_dict("records"),
              "oof_metrics": {k: round(v, 3) for k, v in metrics(out["Rent"].to_numpy(), oof).items()},
              "interval_log": [float(resid.quantile(.1)), float(resid.quantile(.9))]}
    (MODELS / "model_report.json").write_text(json.dumps(report, indent=2))
    return out, report
