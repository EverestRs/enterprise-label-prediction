# 实验记录

## 任务与数据

- 目标：企业二值标签 `target` 预测。
- 训练数据约 7.35 万行，字段涵盖省份/城市、四级行业、注册资本、国企/上市标记、12/36/60 个月工商变更次数、荣誉与科技型企业标签、纳税信用、环保认证、招投标、融资、动产抵押、专利、失信/限高/司法冻结、财务比率等。
- `top100_tags` 在部分文件中为全缺失列，建模时排除。

## 基线结果（来自 `baseline.ipynb`）

```
AUC = 0.70, KS = 0.33, Lift = 2.27, recall = 0.56, precision = 0.11, f1 = 0.18
自定义评分 = 0.4*AUC + 0.4*recall + 0.2*precision
```

## 已尝试方法

1. LightGBM 基线（`baseline.ipynb`）。
2. XGBoost + TargetEncoder + 随机森林特征选择 + 类别不平衡处理（原始 `dp42` 系列 40 个迭代脚本）。
3. CatBoost 训练日志保存在历史 `catboost_info/`。
4. 最终整理版 `src/train.py`：先切分再采样，比较原始数据、SMOTE、随机欠采样、SMOTETomek，并优化分类阈值。

## 文件说明

- `original_ztest.py`：最后整理的一版原始脚本（2025-10-14）。
- `final_submission.csv`：历史提交文件，字段为 `id,probability,prediction`。
- `best_model.pkl` / `scaler.pkl` 已移至 `../artifacts/`，仅作为实验快照，不保证脱离原环境可加载。
