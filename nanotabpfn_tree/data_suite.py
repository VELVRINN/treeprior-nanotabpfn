"""28-dataset OpenML binary benchmark suite for TreePrior-nanoTabPFN (Door 22).

Curates 14 Regime A (Tree-Favored / Irregular) + 14 Regime B (Smooth / Linear / Rotation-Invariant)
public OpenML binary datasets inside gitignored `data/openml_cache/`, with strict fold-isolated
hygiene (zero test-set leakage, documented metadata column drops, minority-class->1 mapping in
train, median/mode imputation, ordinal encoding for tree/PFN models, and OneHotEncoder+StandardScaler
for linear/MLP baselines).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import openml
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OPENML_CACHE_DIR = ROOT / "data" / "openml_cache"


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    regime: str  # "A_tree" or "B_smooth"
    primary_id: int
    fallback_ids: Tuple[int, ...] = ()
    drop_cols: Tuple[str, ...] = ()
    l2o_sensitivity_flag: bool = False


SUITE_28_SPECS: List[DatasetSpec] = [
    # --- Regime A: 14 Tree-Favored / Irregular ---
    DatasetSpec("churn", "A_tree", 46915, (40701,), l2o_sensitivity_flag=True),
    DatasetSpec("phoneme", "A_tree", 44127, (1489,)),
    DatasetSpec("wine", "A_tree", 44091, (973,)),
    DatasetSpec("seismic-bumps", "A_tree", 46956, (1500,)),
    DatasetSpec("space_ga", "A_tree", 737, ()),
    DatasetSpec("Is-this-a-good-customer", "A_tree", 46938, (42931,)),
    DatasetSpec("Fitness_Club", "A_tree", 46927, (), l2o_sensitivity_flag=True),
    DatasetSpec("socmob", "A_tree", 934, ()),
    DatasetSpec("credit-g", "A_tree", 46918, (31,)),
    DatasetSpec("stock", "A_tree", 841, ()),
    DatasetSpec("pm10", "A_tree", 750, ()),
    DatasetSpec("irish", "A_tree", 451, ()),
    DatasetSpec("dresses-sales", "A_tree", 23381, ()),
    DatasetSpec("servo", "A_tree", 747, ()),
    # --- Regime B: 14 Smooth / Linear / Rotation-Invariant ---
    DatasetSpec("wilt", "B_smooth", 40983, ()),
    DatasetSpec("abalone", "B_smooth", 720, ()),
    DatasetSpec("banknote-authentication", "B_smooth", 1462, ()),
    DatasetSpec("diabetes", "B_smooth", 46921, (37,)),
    DatasetSpec("blood-transfusion-service-center", "B_smooth", 46913, (1464,)),
    DatasetSpec("breast-w", "B_smooth", 15, ()),
    DatasetSpec("Australian", "B_smooth", 40981, ()),
    DatasetSpec("ilpd", "B_smooth", 1480, ()),
    DatasetSpec("climate-model-simulation-crashes", "B_smooth", 40994, (), drop_cols=("Study", "Run")),
    DatasetSpec("sa-heart", "B_smooth", 1498, ()),
    DatasetSpec("wholesale-customers", "B_smooth", 1511, ()),
    DatasetSpec("vertebra-column", "B_smooth", 1524, ()),
    DatasetSpec("heart-statlog", "B_smooth", 53, ()),
    DatasetSpec("prnn_crabs", "B_smooth", 446, (), drop_cols=("index",)),
]


def configure_openml_cache(cache_dir: Path = OPENML_CACHE_DIR) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    openml.config.set_root_cache_directory(str(cache_dir))
    return cache_dir


def _detect_col_types(df: pd.DataFrame) -> Tuple[List[str], List[str]]:
    num_cols: List[str] = []
    cat_cols: List[str] = []
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_bool_dtype(s) or isinstance(s.dtype, pd.CategoricalDtype) or pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s):
            cat_cols.append(col)
        else:
            num_cols.append(col)
    return num_cols, cat_cols


def load_openml_dataset(
    spec: DatasetSpec,
    cache_dir: Path = OPENML_CACHE_DIR,
) -> Tuple[pd.DataFrame, pd.Series, Dict[str, object]]:
    """Fetch one verified OpenML binary dataset cleanly into gitignored cache and drop metadata columns."""
    configure_openml_cache(cache_dir)
    candidate_ids = (spec.primary_id,) + spec.fallback_ids
    last_err: Optional[Exception] = None

    for oid in candidate_ids:
        try:
            ds = openml.datasets.get_dataset(
                oid,
                download_data=True,
                download_qualities=False,
                download_features_meta_data=False,
            )
            X, y, _, _ = ds.get_data(target=ds.default_target_attribute, dataset_format="dataframe")
            if y is None:
                raise ValueError(f"OpenML {oid} returned None target")
            X = X.copy()
            y = pd.Series(y).copy()

            # Drop rows with missing target
            valid_mask = y.notna()
            if not bool(valid_mask.all()):
                X = X.loc[valid_mask].reset_index(drop=True)
                y = y.loc[valid_mask].reset_index(drop=True)
            else:
                X = X.reset_index(drop=True)
                y = y.reset_index(drop=True)

            # Drop documented metadata columns pre-split (case-insensitive exact match)
            dropped: List[str] = []
            drop_lower = {c.lower() for c in spec.drop_cols}
            for col in list(X.columns):
                if col.lower() in drop_lower:
                    X = X.drop(columns=[col])
                    dropped.append(col)

            # Drop strictly constant columns if any
            const_cols = [c for c in X.columns if X[c].nunique(dropna=True) <= 1]
            if const_cols:
                X = X.drop(columns=const_cols)
                dropped.extend(const_cols)

            uniq_y = pd.unique(y)
            if len(uniq_y) != 2:
                raise ValueError(f"OpenML {oid} ({spec.name}) is not binary: {len(uniq_y)} classes")

            n_rows, n_cols = X.shape
            if not (100 <= n_rows <= 5000 and 4 <= n_cols <= 20):
                raise ValueError(
                    f"OpenML {oid} ({spec.name}) shape ({n_rows}, {n_cols}) outside [100..5000] x [4..20]"
                )

            num_cols, cat_cols = _detect_col_types(X)
            # Determine global minority class rate for manifest stats (actual train mapping is done per fold)
            vc = y.value_counts()
            min_rate = float(vc.min() / vc.sum())

            meta = {
                "name": spec.name,
                "regime": spec.regime,
                "openml_id": int(oid),
                "openml_name": str(ds.name),
                "n_rows": int(n_rows),
                "n_features": int(n_cols),
                "n_num": int(len(num_cols)),
                "n_cat": int(len(cat_cols)),
                "is_pure_numeric": bool(len(cat_cols) == 0),
                "in_noise_envelope_d_le_10": bool(n_cols <= 10),
                "minority_rate": round(min_rate, 4),
                "missing_cells": int(X.isna().sum().sum()),
                "dropped_cols": dropped,
                "l2o_sensitivity_flag": bool(spec.l2o_sensitivity_flag),
            }
            return X, y, meta
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            continue

    raise RuntimeError(f"Failed to load {spec.name} across IDs {candidate_ids}: {last_err}")


def map_binary_target_from_train(
    y_train_raw: pd.Series,
    y_test_raw: pd.Series,
) -> Tuple[np.ndarray, np.ndarray]:
    """Map the minority class in y_train strictly to 1 (zero test-set leakage)."""
    vc = y_train_raw.value_counts()
    if len(vc) != 2:
        raise ValueError(f"Train split does not have 2 classes: {vc.to_dict()}")
    # Tie-breaker deterministic by sorted string representation
    if int(vc.iloc[0]) == int(vc.iloc[1]):
        minority_label = sorted(vc.index.tolist(), key=str)[1]
    else:
        minority_label = vc.idxmin()
    y_tr = (y_train_raw == minority_label).to_numpy(dtype=np.int64)
    y_te = (y_test_raw == minority_label).to_numpy(dtype=np.int64)
    return y_tr, y_te


def get_5fold_splits(y_raw: pd.Series, seed: int = 42) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Deterministic 5-fold stratified split indices."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    y_codes = pd.Categorical(y_raw).codes
    return [(tr_idx, te_idx) for tr_idx, te_idx in skf.split(np.zeros(len(y_codes)), y_codes)]


def stratified_context_subsample(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    max_ctx: int = 256,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Stratified subsample of X_train to max_ctx rows when N_train > max_ctx, preserving both classes."""
    n = X_tr.shape[0]
    if n <= max_ctx:
        return X_tr, y_tr
    rng = np.random.default_rng(seed)
    idx0 = np.where(y_tr == 0)[0]
    idx1 = np.where(y_tr == 1)[0]
    p1 = len(idx1) / float(n)
    n1 = max(2, min(len(idx1), int(round(max_ctx * p1))))
    n0 = max_ctx - n1
    if n0 > len(idx0):
        n0 = len(idx0)
        n1 = max_ctx - n0
    sel0 = rng.choice(idx0, size=n0, replace=False)
    sel1 = rng.choice(idx1, size=n1, replace=False)
    sel = np.concatenate([sel0, sel1])
    rng.shuffle(sel)
    return X_tr[sel], y_tr[sel]


def preprocess_fold_numeric(
    X_train_df: pd.DataFrame,
    X_test_df: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fold-isolated numeric + ordinal preprocessing (for NanoTabPFN, LightGBM, RandomForest)."""
    num_cols, cat_cols = _detect_col_types(X_train_df)
    transformers = []
    if num_cols:
        transformers.append(("num", SimpleImputer(strategy="median"), num_cols))
    if cat_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        (
                            "ord",
                            OrdinalEncoder(
                                handle_unknown="use_encoded_value",
                                unknown_value=-1,
                                encoded_missing_value=-1,
                            ),
                        ),
                    ]
                ),
                cat_cols,
            )
        )
    ct = ColumnTransformer(transformers=transformers, remainder="drop")
    # Convert categorical/string columns to object strings safely so sklearn never chokes on StringDtype
    X_tr_c = X_train_df.copy()
    X_te_c = X_test_df.copy()
    for c in cat_cols:
        X_tr_c[c] = X_tr_c[c].astype(object)
        X_te_c[c] = X_te_c[c].astype(object)

    X_tr = np.asarray(ct.fit_transform(X_tr_c), dtype=np.float32)
    X_te = np.asarray(ct.transform(X_te_c), dtype=np.float32)
    X_tr = np.nan_to_num(X_tr, nan=0.0, posinf=0.0, neginf=0.0)
    X_te = np.nan_to_num(X_te, nan=0.0, posinf=0.0, neginf=0.0)
    assert np.isfinite(X_tr).all() and np.isfinite(X_te).all()
    return X_tr, X_te


def preprocess_fold_linear(
    X_train_df: pd.DataFrame,
    X_test_df: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fold-isolated OneHotEncoder + StandardScaler preprocessing (for LogisticRegression & MLP)."""
    num_cols, cat_cols = _detect_col_types(X_train_df)
    transformers = []
    if num_cols:
        transformers.append(
            (
                "num",
                Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]),
                num_cols,
            )
        )
    if cat_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat_cols,
            )
        )
    ct = ColumnTransformer(transformers=transformers, remainder="drop")
    X_tr_c = X_train_df.copy()
    X_te_c = X_test_df.copy()
    for c in cat_cols:
        X_tr_c[c] = X_tr_c[c].astype(object)
        X_te_c[c] = X_te_c[c].astype(object)

    X_tr = np.asarray(ct.fit_transform(X_tr_c), dtype=np.float32)
    X_te = np.asarray(ct.transform(X_te_c), dtype=np.float32)
    X_tr = np.nan_to_num(X_tr, nan=0.0, posinf=0.0, neginf=0.0)
    X_te = np.nan_to_num(X_te, nan=0.0, posinf=0.0, neginf=0.0)
    assert np.isfinite(X_tr).all() and np.isfinite(X_te).all()
    return X_tr, X_te
