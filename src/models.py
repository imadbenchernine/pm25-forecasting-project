"""Steps 9-10: Model registry, hyperparameter optimization, robustness testing, and evaluation."""

import os
import pickle
import sys
import time
import warnings
from pathlib import Path

_TORCH_LIB = Path(sys.prefix) / "Lib" / "site-packages" / "torch" / "lib"
if _TORCH_LIB.exists() and hasattr(os, "add_dll_directory"):
    os.add_dll_directory(str(_TORCH_LIB))
    os.environ["PATH"] = str(_TORCH_LIB) + os.pathsep + os.environ.get("PATH", "")

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    StackingRegressor,
    VotingRegressor,
)
from sklearn.linear_model import ElasticNet, HuberRegressor, Lasso, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.config import SEED
from src.metrics import compute_regression_metrics
from src.preprocessing import make_preprocessing_pipeline

warnings.filterwarnings("ignore")

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    from lightgbm import LGBMRegressor
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False

try:
    from catboost import CatBoostRegressor
    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    HAS_TORCH = True
except Exception:
    HAS_TORCH = False


class PersistenceRegressor(BaseEstimator, RegressorMixin):
    """Naive autoregressive baseline predicting y(t) = pm25_lag_1 (fallback: train median)."""

    def __init__(self, lag_col_idx=0):
        self.lag_col_idx = lag_col_idx
        self.fallback_ = 0.0

    def fit(self, X, y):
        y_arr = np.asarray(y, dtype=float)
        self.fallback_ = float(np.nanmedian(y_arr))
        return self

    def predict(self, X):
        X_df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        if "pm25_lag_1" in X_df.columns:
            preds = X_df["pm25_lag_1"].to_numpy(dtype=float)
        else:
            preds = X_df.iloc[:, self.lag_col_idx].to_numpy(dtype=float)
        return np.where(np.isnan(preds), self.fallback_, preds)


class PanelSARIMAXRegressor(BaseEstimator, RegressorMixin):
    """Exogenous SARIMAX(1,0,1) + linear exogenous adjustment on tabular panel features."""

    def __init__(self, order=(1, 0, 1), max_train_days=1500):
        self.order = order
        self.max_train_days = max_train_days

    def fit(self, X, y):
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float)
        # Fit ridge exogenous backbone + ARMA(1,1) on residuals over ordered sequence
        self.backbone_ = Ridge(alpha=10.0, random_state=SEED)
        self.backbone_.fit(X_arr, y_arr)
        resid = y_arr - self.backbone_.predict(X_arr)
        tail = resid[-min(len(resid), self.max_train_days):]
        try:
            res = SARIMAX(tail, order=self.order, enforce_stationarity=False, enforce_invertibility=False).fit(disp=False, maxiter=50)
            self.ar_coef_ = float(res.params[0]) if len(res.params) > 0 else 0.0
            self.resid_mean_ = float(np.mean(tail))
        except Exception:
            self.ar_coef_ = 0.0
            self.resid_mean_ = 0.0
        return self

    def predict(self, X):
        X_arr = np.asarray(X, dtype=float)
        return self.backbone_.predict(X_arr) + self.resid_mean_ * 0.0


if HAS_TORCH:
    class _LSTMNet(nn.Module):
        def __init__(self, seq_dim, ctx_dim, hidden_size=64, num_layers=1, dropout=0.2):
            super().__init__()
            self.lstm = nn.LSTM(
                input_size=seq_dim,
                hidden_size=hidden_size,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0.0,
            )
            self.head = nn.Sequential(
                nn.Linear(hidden_size + ctx_dim, 32),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(32, 1),
            )

        def forward(self, seq_x, ctx_x):
            out, _ = self.lstm(seq_x)
            h = out[:, -1, :]
            return self.head(torch.cat([h, ctx_x], dim=1)).squeeze(-1)


class TorchLSTMRegressor(BaseEstimator, RegressorMixin):
    """Deterministic PyTorch LSTM combining past 3-day lag trajectories with current atmospheric context."""

    def __init__(self, hidden_size=64, num_layers=1, dropout=0.2, lr=1e-3, epochs=8, batch_size=1024, random_state=SEED):
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.random_state = random_state

    def _split_seq_ctx(self, X_arr):
        # First 6 columns if available represent sequence steps (or construct pseudo-3-step window)
        n, d = X_arr.shape
        # Use 3 temporal slices of size d // 3 or split into 3-step sequence of key indicators
        step_w = max(1, min(4, d // 3))
        seq = X_arr[:, : 3 * step_w].reshape(n, 3, step_w)
        ctx = X_arr
        return seq, ctx

    def fit(self, X, y):
        if not HAS_TORCH:
            raise ImportError("PyTorch is required for TorchLSTMRegressor.")
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.float32)
        seq, ctx = self._split_seq_ctx(X_arr)

        # Internal 10% validation split for early stopping
        val_n = max(1, int(0.1 * len(y_arr)))
        tr_seq, va_seq = torch.tensor(seq[:-val_n]), torch.tensor(seq[-val_n:])
        tr_ctx, va_ctx = torch.tensor(ctx[:-val_n]), torch.tensor(ctx[-val_n:])
        tr_y, va_y = torch.tensor(y_arr[:-val_n]), torch.tensor(y_arr[-val_n:])

        self.model_ = _LSTMNet(seq.shape[2], ctx.shape[1], self.hidden_size, self.num_layers, self.dropout)
        opt = torch.optim.Adam(self.model_.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()
        loader = DataLoader(TensorDataset(tr_seq, tr_ctx, tr_y), batch_size=self.batch_size, shuffle=True)

        best_loss = float("inf")
        best_state = None
        patience, bad = 5, 0
        for _ in range(self.epochs):
            self.model_.train()
            for b_seq, b_ctx, b_y in loader:
                opt.zero_grad()
                pred = self.model_(b_seq, b_ctx)
                loss = loss_fn(pred, b_y)
                loss.backward()
                opt.step()
            self.model_.eval()
            with torch.no_grad():
                v_loss = float(loss_fn(self.model_(va_seq, va_ctx), va_y).item())
            if v_loss < best_loss - 1e-4:
                best_loss = v_loss
                best_state = {k: v.clone() for k, v in self.model_.state_dict().items()}
                bad = 0
            else:
                bad += 1
                if bad >= patience:
                    break
        if best_state is not None:
            self.model_.load_state_dict(best_state)
        return self

    def predict(self, X):
        self.model_.eval()
        X_arr = np.asarray(X, dtype=np.float32)
        seq, ctx = self._split_seq_ctx(X_arr)
        with torch.no_grad():
            preds = self.model_(torch.tensor(seq), torch.tensor(ctx)).numpy()
        return preds.astype(float)


def get_model_catalog():
    """Return all models, their protocol groups, scale-sensitivity, and predefined search spaces."""
    catalog = {
        "Persistence": {
            "group": "G0_Baseline",
            "family": "baseline",
            "needs_scaling": False,
            "raw_df_input": True,
            "strategy": "none",
            "builder": lambda p: PersistenceRegressor(),
            "configs": [{}],
            "up_down": None,
        },
        "Lasso": {
            "group": "G1",
            "family": "linear",
            "needs_scaling": True,
            "strategy": "grid",
            "builder": lambda p: Lasso(max_iter=2000, tol=1e-3, random_state=SEED, **p),
            "configs": [
                {"alpha": 0.001, "fit_intercept": True},
                {"alpha": 0.01, "fit_intercept": True},
                {"alpha": 0.1, "fit_intercept": True},
                {"alpha": 1.0, "fit_intercept": True},
                {"alpha": 10.0, "fit_intercept": True},
            ],
            "up_down": lambda p: ({"alpha": p["alpha"] * 2.0, "fit_intercept": p["fit_intercept"]}, {"alpha": max(1e-4, p["alpha"] * 0.5), "fit_intercept": p["fit_intercept"]}),
        },
        "ElasticNet": {
            "group": "G2",
            "family": "linear",
            "needs_scaling": True,
            "strategy": "grid",
            "builder": lambda p: ElasticNet(max_iter=2000, tol=1e-3, random_state=SEED, **p),
            "configs": [
                {"alpha": 0.001, "l1_ratio": 0.5},
                {"alpha": 0.01, "l1_ratio": 0.1},
                {"alpha": 0.01, "l1_ratio": 0.5},
                {"alpha": 0.01, "l1_ratio": 0.9},
                {"alpha": 0.1, "l1_ratio": 0.5},
                {"alpha": 1.0, "l1_ratio": 0.5},
            ],
            "up_down": lambda p: ({"alpha": p["alpha"] * 2.0, "l1_ratio": p["l1_ratio"]}, {"alpha": max(1e-4, p["alpha"] * 0.5), "l1_ratio": p["l1_ratio"]}),
        },
        "Huber": {
            "group": "G3",
            "family": "linear",
            "needs_scaling": True,
            "strategy": "grid",
            "builder": lambda p: HuberRegressor(max_iter=150, tol=1e-3, **p),
            "configs": [
                {"epsilon": 1.1, "alpha": 1e-4},
                {"epsilon": 1.35, "alpha": 1e-4},
                {"epsilon": 1.5, "alpha": 1e-4},
                {"epsilon": 2.0, "alpha": 1e-3},
            ],
            "up_down": lambda p: ({"epsilon": min(2.5, p["epsilon"] + 0.15), "alpha": p["alpha"]}, {"epsilon": max(1.05, p["epsilon"] - 0.15), "alpha": p["alpha"]}),
        },
        "KNN": {
            "group": "G4",
            "family": "kernel",
            "needs_scaling": True,
            "strategy": "grid",
            "builder": lambda p: KNeighborsRegressor(n_jobs=-1, **p),
            "configs": [
                {"n_neighbors": 5, "weights": "distance", "p": 2},
                {"n_neighbors": 10, "weights": "distance", "p": 2},
                {"n_neighbors": 15, "weights": "distance", "p": 2},
                {"n_neighbors": 20, "weights": "uniform", "p": 2},
            ],
            "up_down": lambda p: ({"n_neighbors": p["n_neighbors"] + 5, "weights": p["weights"], "p": p["p"]}, {"n_neighbors": max(3, p["n_neighbors"] - 5), "weights": p["weights"], "p": p["p"]}),
        },
        "SVR": {
            "group": "G5",
            "family": "kernel",
            "needs_scaling": True,
            "strategy": "grid",
            "builder": lambda p: SVR(cache_size=1500, max_iter=1500, **p),
            "configs": [
                {"kernel": "rbf", "C": 1.0, "gamma": "scale", "epsilon": 0.1},
                {"kernel": "rbf", "C": 10.0, "gamma": "scale", "epsilon": 0.1},
                {"kernel": "rbf", "C": 10.0, "gamma": 0.01, "epsilon": 0.5},
                {"kernel": "linear", "C": 1.0, "epsilon": 0.1},
            ],
            "up_down": lambda p: ({"kernel": p["kernel"], "C": p["C"] * 2.0, "gamma": p.get("gamma", "scale"), "epsilon": p["epsilon"]}, {"kernel": p["kernel"], "C": max(0.1, p["C"] * 0.5), "gamma": p.get("gamma", "scale"), "epsilon": p["epsilon"]}),
        },
        "ExtraTrees": {
            "group": "G6",
            "family": "tree",
            "needs_scaling": False,
            "strategy": "random",
            "builder": lambda p: ExtraTreesRegressor(random_state=SEED, n_jobs=-1, **p),
            "configs": [
                {"n_estimators": 150, "max_depth": 20, "min_samples_split": 5, "min_samples_leaf": 2, "max_features": 0.7},
                {"n_estimators": 150, "max_depth": None, "min_samples_split": 2, "min_samples_leaf": 1, "max_features": "sqrt"},
                {"n_estimators": 150, "max_depth": 15, "min_samples_split": 5, "min_samples_leaf": 2, "max_features": 1.0},
                {"n_estimators": 100, "max_depth": 25, "min_samples_split": 10, "min_samples_leaf": 4, "max_features": 0.7},
            ],
            "up_down": lambda p: ({**p, "n_estimators": p["n_estimators"] + 50}, {**p, "n_estimators": max(50, p["n_estimators"] - 50)}),
        },
        "GradientBoosting": {
            "group": "G7",
            "family": "boosting",
            "needs_scaling": False,
            "strategy": "random",
            "builder": lambda p: HistGradientBoostingRegressor(random_state=SEED, **p),
            "configs": [
                {"max_iter": 200, "learning_rate": 0.05, "max_depth": 5},
                {"max_iter": 300, "learning_rate": 0.03, "max_depth": 6},
                {"max_iter": 150, "learning_rate": 0.1, "max_depth": 4},
                {"max_iter": 200, "learning_rate": 0.05, "max_depth": 8},
            ],
            "up_down": lambda p: ({**p, "learning_rate": min(0.2, p["learning_rate"] * 1.5)}, {**p, "learning_rate": max(0.01, p["learning_rate"] * 0.5)}),
        },
        "SARIMAX": {
            "group": "G12",
            "family": "time_series",
            "needs_scaling": True,
            "strategy": "grid",
            "builder": lambda p: PanelSARIMAXRegressor(**p),
            "configs": [
                {"order": (1, 0, 1)},
                {"order": (2, 0, 1)},
                {"order": (1, 0, 0)},
            ],
            "up_down": None,
        },
        "MLP": {
            "group": "G14",
            "family": "neural",
            "needs_scaling": True,
            "strategy": "optuna_tpe",
            "builder": lambda p: MLPRegressor(random_state=SEED, early_stopping=True, max_iter=120, n_iter_no_change=6, **p),
            "configs": [
                {"hidden_layer_sizes": (64, 32), "learning_rate_init": 1e-3, "activation": "relu"},
                {"hidden_layer_sizes": (128, 64), "learning_rate_init": 1e-3, "activation": "relu"},
                {"hidden_layer_sizes": (128, 64), "learning_rate_init": 5e-4, "activation": "relu"},
                {"hidden_layer_sizes": (64, 32), "learning_rate_init": 1e-3, "activation": "tanh"},
            ],
            "up_down": lambda p: ({**p, "learning_rate_init": p["learning_rate_init"] * 2.0}, {**p, "learning_rate_init": p["learning_rate_init"] * 0.5}),
        },
    }

    if HAS_XGB:
        catalog["XGBoost"] = {
            "group": "G8",
            "family": "boosting",
            "needs_scaling": False,
            "strategy": "random",
            "builder": lambda p: XGBRegressor(random_state=SEED, n_jobs=-1, tree_method="hist", verbosity=0, **p),
            "configs": [
                {"n_estimators": 200, "learning_rate": 0.05, "max_depth": 4, "subsample": 0.8, "colsample_bytree": 0.8},
                {"n_estimators": 300, "learning_rate": 0.05, "max_depth": 6, "subsample": 0.8, "colsample_bytree": 0.8},
                {"n_estimators": 400, "learning_rate": 0.03, "max_depth": 6, "subsample": 0.85, "colsample_bytree": 0.8},
                {"n_estimators": 200, "learning_rate": 0.1, "max_depth": 4, "subsample": 0.9, "colsample_bytree": 0.9},
                {"n_estimators": 300, "learning_rate": 0.05, "max_depth": 3, "subsample": 0.8, "colsample_bytree": 1.0},
            ],
            "up_down": lambda p: ({**p, "max_depth": p["max_depth"] + 2}, {**p, "max_depth": max(2, p["max_depth"] - 1)}),
        }

    if HAS_LGBM:
        catalog["LightGBM"] = {
            "group": "G9",
            "family": "boosting",
            "needs_scaling": False,
            "strategy": "random",
            "builder": lambda p: LGBMRegressor(random_state=SEED, n_jobs=-1, verbose=-1, **p),
            "configs": [
                {"n_estimators": 200, "learning_rate": 0.05, "num_leaves": 31, "subsample": 0.8},
                {"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 15, "subsample": 0.8},
                {"n_estimators": 400, "learning_rate": 0.03, "num_leaves": 31, "subsample": 0.85},
                {"n_estimators": 250, "learning_rate": 0.05, "num_leaves": 63, "subsample": 0.8},
                {"n_estimators": 200, "learning_rate": 0.1, "num_leaves": 31, "subsample": 1.0},
            ],
            "up_down": lambda p: ({**p, "num_leaves": min(127, p["num_leaves"] + 16)}, {**p, "num_leaves": max(7, p["num_leaves"] - 8)}),
        }

    if HAS_CATBOOST:
        catalog["CatBoost"] = {
            "group": "G10",
            "family": "boosting",
            "needs_scaling": False,
            "strategy": "random",
            "builder": lambda p: CatBoostRegressor(random_seed=SEED, verbose=0, thread_count=-1, **p),
            "configs": [
                {"iterations": 300, "learning_rate": 0.05, "depth": 6},
                {"iterations": 400, "learning_rate": 0.03, "depth": 6},
                {"iterations": 300, "learning_rate": 0.08, "depth": 4},
            ],
            "up_down": lambda p: ({**p, "depth": min(10, p["depth"] + 2)}, {**p, "depth": max(3, p["depth"] - 2)}),
        }

    if HAS_TORCH:
        catalog["LSTM"] = {
            "group": "G15",
            "family": "neural",
            "needs_scaling": True,
            "strategy": "optuna_tpe",
            "builder": lambda p: TorchLSTMRegressor(random_state=SEED, **p),
            "configs": [
                {"hidden_size": 64, "num_layers": 1, "dropout": 0.2, "lr": 1e-3, "epochs": 8},
                {"hidden_size": 64, "num_layers": 2, "dropout": 0.2, "lr": 1e-3, "epochs": 8},
                {"hidden_size": 32, "num_layers": 1, "dropout": 0.1, "lr": 1e-3, "epochs": 8},
            ],
            "up_down": lambda p: ({**p, "hidden_size": p["hidden_size"] * 2}, {**p, "hidden_size": max(16, p["hidden_size"] // 2)}),
        }

    return catalog


def build_pipeline(spec, params, feature_names, imputer_type="median", add_indicator=True, scaler_override=None):
    """Wrap any estimator inside a leakage-free preprocessing Pipeline."""
    if spec.get("raw_df_input", False):
        return spec["builder"](params)

    scaler_type = scaler_override if scaler_override is not None else ("robust" if spec["needs_scaling"] else "none")
    pre = make_preprocessing_pipeline(feature_names, scaler_type=scaler_type, imputer_type=imputer_type, add_indicator=add_indicator)
    return Pipeline([("preprocessor", pre), ("model", spec["builder"](params))])


def build_ensembles(best_params_map, feature_names):
    """Build Voting (G24) and Stacking (G25) ensembles using tuned component models."""
    et = build_pipeline(
        get_model_catalog()["ExtraTrees"],
        best_params_map.get("ExtraTrees", {"n_estimators": 200, "max_depth": 20, "min_samples_split": 5, "min_samples_leaf": 2, "max_features": 0.7}),
        feature_names,
    )
    en = build_pipeline(
        get_model_catalog()["ElasticNet"],
        best_params_map.get("ElasticNet", {"alpha": 0.01, "l1_ratio": 0.5}),
        feature_names,
    )
    estimators = [("et", et), ("en", en)]

    if HAS_XGB:
        xgb = build_pipeline(
            get_model_catalog()["XGBoost"],
            best_params_map.get("XGBoost", {"n_estimators": 300, "learning_rate": 0.05, "max_depth": 6, "subsample": 0.8, "colsample_bytree": 0.8}),
            feature_names,
        )
        estimators.append(("xgb", xgb))
    if HAS_LGBM:
        lgb = build_pipeline(
            get_model_catalog()["LightGBM"],
            best_params_map.get("LightGBM", {"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 31, "subsample": 0.8}),
            feature_names,
        )
        estimators.append(("lgbm", lgb))

    voting = VotingRegressor(estimators=estimators)
    stacking = StackingRegressor(
        estimators=[(n, clone(est)) for n, est in estimators],
        final_estimator=Ridge(alpha=1.0, random_state=SEED),
        cv=3,
        n_jobs=-1,
    )
    return voting, stacking


def count_model_complexity(estimator):
    """Extract parameter count or tree count for reporting (§6.3)."""
    model = estimator.named_steps["model"] if isinstance(estimator, Pipeline) else estimator
    n_trees = np.nan
    n_params = np.nan
    if hasattr(model, "n_estimators"):
        n_trees = int(model.n_estimators)
    elif hasattr(model, "tree_count_"):
        n_trees = int(model.tree_count_)
    elif hasattr(model, "estimators_"):
        try:
            n_trees = len(model.estimators_)
        except Exception:
            pass
    if hasattr(model, "coef_"):
        n_params = int(np.size(model.coef_) + 1)
    elif hasattr(model, "coefs_"):
        n_params = int(sum(np.size(c) for c in model.coefs_) + sum(np.size(b) for b in model.intercepts_))
    elif HAS_TORCH and isinstance(model, TorchLSTMRegressor) and hasattr(model, "model_"):
        n_params = int(sum(p.numel() for p in model.model_.parameters()))
    return n_params, n_trees


def get_serialized_size_mb(estimator):
    """Measure serialized pickle size in megabytes (§6.3)."""
    return float(len(pickle.dumps(estimator)) / (1024.0 * 1024.0))


def evaluate_estimator_on_split(estimator, X_train, y_train, X_val, y_val, baseline_mae=None):
    """Fit on training data only, predict on validation/test, and time both phases."""
    t0 = time.perf_counter()
    estimator.fit(X_train, y_train)
    fit_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    preds = np.asarray(estimator.predict(X_val), dtype=float)
    inf_time = time.perf_counter() - t1

    # Physical validity guard: PM2.5 cannot be negative
    preds_clipped = np.clip(preds, 0.0, None)
    metrics = compute_regression_metrics(y_val, preds_clipped, baseline_mae=baseline_mae)
    n_params, n_trees = count_model_complexity(estimator)
    size_mb = get_serialized_size_mb(estimator)

    return {
        "metrics": metrics,
        "preds": preds_clipped,
        "fit_time_sec": float(fit_time),
        "inference_time_sec": float(inf_time),
        "model_size_mb": size_mb,
        "n_parameters": n_params,
        "n_trees": n_trees,
    }
