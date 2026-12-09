"""企业标签二分类：缺失值处理、类别编码、不平衡采样、XGBoost 阈值优化。"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from imblearn.combine import SMOTETomek
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

RANDOM_STATE = 42


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=root / "data", help="包含 train.csv、test.csv 的目录")
    parser.add_argument("--output-dir", type=Path, default=root / "outputs", help="模型与提交文件输出目录")
    return parser.parse_args()


def make_model() -> XGBClassifier:
    return XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        n_estimators=100,
        max_depth=3,
        learning_rate=0.1,
        subsample=1.0,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def load_data(data_dir: Path):
    train = pd.read_csv(data_dir / "train.csv", low_memory=False)
    test = pd.read_csv(data_dir / "test.csv", low_memory=False)
    train = train[train["target"].isin([0, 1])].copy()
    train["target"] = train["target"].astype(int)

    common_cols = [
        c for c in train.columns
        if c in test.columns and c not in {"target", "company_id"}
    ]
    X = train[common_cols].copy()
    y = train["target"]
    X_test = test[common_cols].copy()

    drop_cols = [
        c for c in X.columns
        if X[c].nunique(dropna=False) <= 1 or X[c].nunique(dropna=False) == len(X)
    ]
    if drop_cols:
        print(f"移除无信息特征: {drop_cols}")
        X = X.drop(columns=drop_cols)
        X_test = X_test.drop(columns=drop_cols, errors="ignore")

    numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns
    categorical_cols = X.select_dtypes(include=["object", "category"]).columns

    for col in numeric_cols:
        median = X[col].median()
        X[col] = X[col].fillna(median)
        X_test[col] = X_test[col].fillna(median)

    for col in categorical_cols:
        modes = X[col].mode(dropna=True)
        fill = modes.iloc[0] if not modes.empty else "missing"
        X[col] = X[col].fillna(fill)
        X_test[col] = X_test[col].fillna(fill)
        mapping = {value: i for i, value in enumerate(X[col].unique())}
        X[col] = X[col].map(mapping)
        X_test[col] = X_test[col].map(mapping).fillna(-1).astype(int)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_test_scaled = scaler.transform(X_test)
    print(f"训练集 {X_scaled.shape}, 测试集 {X_test_scaled.shape}, 正样本比例 {y.mean():.4f}")
    return X_scaled, y, X_test_scaled, test, scaler


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()

    X, y, X_test, test, scaler = load_data(args.data_dir)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    samplers = {
        "原始数据": None,
        "SMOTE过采样": SMOTE(random_state=RANDOM_STATE, sampling_strategy=0.5),
        "随机欠采样": RandomUnderSampler(random_state=RANDOM_STATE, sampling_strategy=0.8),
        "SMOTETomek混合采样": SMOTETomek(random_state=RANDOM_STATE),
    }

    best_score = -1.0
    best_sampler_name = None
    best_threshold = 0.5

    for name, sampler in samplers.items():
        X_sampled, y_sampled = (
            (X_train, y_train)
            if sampler is None
            else sampler.fit_resample(X_train, y_train)
        )
        model = make_model().fit(X_sampled, y_sampled)
        val_prob = model.predict_proba(X_val)[:, 1]
        auc = roc_auc_score(y_val, val_prob)

        local_best_score = -1.0
        local_best_threshold = 0.5
        for threshold in np.arange(0.1, 0.9, 0.05):
            pred = (val_prob >= threshold).astype(int)
            recall = recall_score(y_val, pred, zero_division=0)
            precision = precision_score(y_val, pred, zero_division=0)
            score = 0.5 * auc + 0.3 * recall + 0.2 * precision
            if score > local_best_score:
                local_best_score = score
                local_best_threshold = threshold

        print(f"{name}: AUC={auc:.4f}, 阈值={local_best_threshold:.2f}, 自定义评分={local_best_score:.4f}")
        if local_best_score > best_score:
            best_score = local_best_score
            best_sampler_name = name
            best_threshold = local_best_threshold

    print(f"最优采样方式: {best_sampler_name}, 最优阈值: {best_threshold:.2f}")

    sampler = samplers[best_sampler_name]
    X_full, y_full = (X, y) if sampler is None else sampler.fit_resample(X, y)
    final_model = make_model().fit(X_full, y_full)

    probability = final_model.predict_proba(X_test)[:, 1]
    prediction = (probability >= best_threshold).astype(int)
    submission = pd.DataFrame(
        {
            "id": test["company_id"],
            "probability": probability.round(4),
            "prediction": prediction,
        }
    )
    submission.to_csv(args.output_dir / "submission.csv", index=False)
    joblib.dump(final_model, args.output_dir / "best_model.pkl")
    joblib.dump(scaler, args.output_dir / "scaler.pkl")

    print(f"提交文件: {args.output_dir / 'submission.csv'} ({len(submission)} 行)")
    print(f"总耗时: {time.time() - started:.1f} 秒")


if __name__ == "__main__":
    main()
