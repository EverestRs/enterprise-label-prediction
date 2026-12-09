import pathlib, time, joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, recall_score, precision_score, classification_report
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.combine import SMOTETomek

# 配置和常量
DATA_DIR = pathlib.Path(".")
START = time.time()
RANDOM_STATE = 42


# ---------------------- 1. 读数据和基础预处理 ----------------------------------------------------------------
def load_and_preprocess_data():
    print("1. 读取和预处理数据...")
    # 读取数据
    train_df = pd.read_csv(DATA_DIR / "train.csv", low_memory=False)
    test_df = pd.read_csv(DATA_DIR / "test.csv", low_memory=False)

    # 确保标签是整数类型且只包含0和1
    if 'target' in train_df.columns:
        train_df['target'] = train_df['target'].astype(int)
        train_df = train_df[train_df['target'].isin([0, 1])]
        print(f"训练集标签分布: {train_df['target'].value_counts().to_dict()}")
        print(f"标签数据类型: {train_df['target'].dtype}")

    # 确保特征一致（排除target和company_id，company_id是标识列不参与建模）
    common_cols = list(set(train_df.columns) & set(test_df.columns) - {'target', 'company_id'})
    X_train = train_df[common_cols].copy()
    y_train = train_df['target'].copy() if 'target' in train_df.columns else None
    X_test = test_df[common_cols].copy()

    # 移除常量特征和唯一值特征
    drop_cols = []
    for col in X_train.columns:
        if X_train[col].nunique() <= 1 or X_train[col].nunique() == len(X_train):
            drop_cols.append(col)

    if drop_cols:
        print(f"移除无信息特征: {drop_cols}")
        X_train = X_train.drop(columns=drop_cols)
        X_test = X_test.drop(columns=drop_cols)

    # 处理缺失值
    num_cols = X_train.select_dtypes(include=["int64", "float64"]).columns
    cat_cols = X_train.select_dtypes(include=["object", "category"]).columns

    # 填充数值型缺失值（用训练集统计量避免数据泄露）
    for col in num_cols:
        median_val = X_train[col].median()
        X_train[col].fillna(median_val, inplace=True)
        X_test[col].fillna(median_val, inplace=True)

    # 填充分类型缺失值
    for col in cat_cols:
        mode_val = X_train[col].mode()[0]
        X_train[col].fillna(mode_val, inplace=True)
        X_test[col].fillna(mode_val, inplace=True)

    # 对分类型特征进行编码
    for col in cat_cols:
        unique_vals = X_train[col].unique()
        val_map = {val: i for i, val in enumerate(unique_vals)}
        X_train[col] = X_train[col].map(val_map)
        X_test[col] = X_test[col].apply(lambda x: val_map.get(x, -1))  # 处理测试集新类别

    # 标准化特征
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    print(f"处理后训练集形状: {X_train.shape}")
    print(f"处理后测试集形状: {X_test.shape}")
    print(f"测试集company_id列是否存在: {'company_id' in test_df.columns}")  # 验证标识列存在性

    return X_train, y_train, X_test, test_df, scaler


# ---------------------- 2. 采样方案（处理类别不平衡） ----------------------
def sample_data(X_train, y_train):
    print("\n2. 生成采样方案...")
    y_train = y_train.astype(int)

    sampling_methods = {
        "原始数据": (X_train, y_train),
        "SMOTE过采样": SMOTE(random_state=RANDOM_STATE, sampling_strategy=0.5).fit_resample(X_train, y_train),
        "随机欠采样": RandomUnderSampler(random_state=RANDOM_STATE, sampling_strategy=0.8).fit_resample(X_train,
                                                                                                        y_train),
        "SMOTETomek混合采样": SMOTETomek(random_state=RANDOM_STATE).fit_resample(X_train, y_train)
    }

    # 打印每种采样的类别分布
    for name, (X, y) in sampling_methods.items():
        y = y.astype(int)
        sampling_methods[name] = (X, y)
        print(f"{name} 类别分布: 负样本={np.bincount(y)[0]}, 正样本={np.bincount(y)[1]}")

    return sampling_methods


# ---------------------- 3. 创建XGBoost二分类模型 ----------------------
def create_model():
    print("\n3. 创建模型...")
    model = XGBClassifier(
        objective='binary:logistic',
        eval_metric='logloss',
        n_estimators=100,
        max_depth=3,
        learning_rate=0.1,
        subsample=1.0,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    print(f"模型类型: {type(model)}")
    print(f"是否支持输出概率: {hasattr(model, 'predict_proba')}")

    return model


# ---------------------- 4. 训练和评估（选最优模型） ----------------------
def train_and_evaluate(model, sampling_methods):
    print("\n4. 训练和评估模型...")

    # 分割验证集（分层抽样）
    X_train_raw, y_train_raw = sampling_methods["原始数据"]
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_raw, y_train_raw,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y_train_raw
    )

    best_score = -1
    best_model = None
    best_threshold = 0.5
    best_sampling_name = ""

    # 遍历每种采样方式训练
    for name, (X_sampled, y_sampled) in sampling_methods.items():
        print(f"\n=== 使用 {name} 训练 ===")
        try:
            model_copy = create_model()
            model_copy.fit(X_sampled, y_sampled)

            # 预测验证集概率
            val_prob = model_copy.predict_proba(X_val)[:, 1]
            print(f"验证集预测概率样例: {val_prob[:5].round(4)}")

            # 计算AUC
            auc = roc_auc_score(y_val, val_prob)
            print(f"初始AUC（阈值0.5）: {auc:.4f}")

            # 优化分类阈值
            thresholds = np.arange(0.1, 0.9, 0.05)
            current_best_score = 0
            current_best_threshold = 0.5

            for thresh in thresholds:
                val_pred = (val_prob >= thresh).astype(int)
                rec = recall_score(y_val, val_pred, zero_division=0)
                prec = precision_score(y_val, val_pred, zero_division=0)
                score = 0.5 * auc + 0.3 * rec + 0.2 * prec

                if score > current_best_score:
                    current_best_score = score
                    current_best_threshold = thresh

            print(f"优化后 - 阈值: {current_best_threshold:.2f}, 自定义评分: {current_best_score:.4f}")

            # 更新最优模型
            if current_best_score > best_score:
                best_score = current_best_score
                best_model = model_copy
                best_threshold = current_best_threshold
                best_sampling_name = name

        except Exception as e:
            print(f"训练 {name} 时出错: {str(e)}")
            import traceback
            traceback.print_exc()
            continue

    # 输出最优模型评估
    if best_model is not None:
        print(f"\n=== 最优模型总结 ===")
        print(f"采样方式: {best_sampling_name}")
        print(f"最优阈值: {best_threshold:.2f}")
        print(f"最优自定义评分: {best_score:.4f}")
        val_prob_best = best_model.predict_proba(X_val)[:, 1]
        val_pred_best = (val_prob_best >= best_threshold).astype(int)
        print("验证集分类报告:")
        print(classification_report(y_val, val_pred_best, zero_division=0))
    else:
        print("\n⚠️  没有找到可用的最佳模型")

    return best_model, best_threshold, X_val, y_val


# ---------------------- 5. 预测和保存结果（关键：用company_id作为uuid值） ----------------------
def predict_and_save(model, best_threshold, X_test, test_df, scaler):
    if model is None:
        print("\n⚠️  没有可用模型进行预测")
        return

    print("\n5. 预测和保存结果...")

    # 预测测试集
    test_prob = model.predict_proba(X_test)[:, 1]
    test_pred = (test_prob >= best_threshold).astype(int)

    # 生成提交文件：字段名为uuid，值来自测试集的company_id
    submission = pd.DataFrame({
        "uuid": test_df["company_id"],  # 核心修改：从company_id取值
        "proba": test_prob.round(4),
        "prediction": test_pred
    })

    # 保存结果
    submission.to_csv("final_submission3.csv", index=False)
    joblib.dump(model, "best_model3.pkl")
    joblib.dump(scaler, "scaler3.pkl")

    print(f"✅ 结果已保存:")
    print(f"- 提交文件: final_submission3 .csv (共{len(submission)}条记录)")
    print(f"提交文件前5行预览:")
    print(submission.head())


# ---------------------- 主流程 ----------------------
def main():
    try:
        print("=" * 50)
        print("开始二分类任务流程")
        print("=" * 50)

        X_train, y_train, X_test, test_df, scaler = load_and_preprocess_data()
        sampling_methods = sample_data(X_train, y_train)
        base_model = create_model()
        best_model, best_threshold, X_val, y_val = train_and_evaluate(base_model, sampling_methods)
        predict_and_save(best_model, best_threshold, X_test, test_df, scaler)

        total_time = time.time() - START
        print(f"\n" + "=" * 50)
        print(f"流程结束，总耗时: {total_time:.1f}秒")
        print("=" * 50)
    except Exception as e:
        print(f"\n❌ 运行出错: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
