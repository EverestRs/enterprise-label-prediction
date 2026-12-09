# 企业标签二分类预测

基于企业工商信息、经营变更、资质、财务与风险记录，预测二值标签 `target`。原始实验基线 AUC≈0.70、KS≈0.33。

## 数据说明

`data/` 下为本地保留的数据副本，**不随公开仓库分发**：

- `train.csv`：约 7.35 万行训练数据，含 `target`。
- `test.csv`：测试数据，无标签。
- `数据字典.csv`：字段说明。

该数据集的具体赛事来源和再分发条款未能从本地文件确认；按保守规则，仅限本地学习研究使用，不对外传播、上传公开仓库或用于商业用途。若你要公开本项目，请不要提交 `data/`、`artifacts/` 和 `experiments/final_submission.csv`。

## 目录结构

```
enterprise-label-prediction/
├── data/                      # 数据副本（已 gitignore）
├── src/train.py               # 可直接运行的建模脚本
├── experiments/               # 原始脚本、baseline notebook、历史提交
├── artifacts/                 # 历史模型快照（已 gitignore）
├── outputs/                   # 运行输出（已 gitignore）
├── requirements.txt
└── .gitignore
```

## 运行

```bash
python src/train.py
```

脚本会完成：读取 train/test → 丢弃无信息列 → 按训练集统计量填充缺失值 → 类别编码 → 标准化 → 在训练折上比较原始数据、SMOTE、随机欠采样、SMOTETomek 四种方案 → 用 `0.5*AUC + 0.3*Recall + 0.2*Precision` 选阈值 → 全量重训 → 输出 `outputs/submission.csv`、`best_model.pkl`、`scaler.pkl`。

`src/train.py` 修正了原始 `ztest.py` 中“采样后再切验证集”造成的信息泄漏：现在先切分，再只对训练折采样。

## 方法要点

见 `experiments/results.md`。
