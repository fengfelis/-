# 商品未来数据推测模型（Forecasting Model）

本目��包含用于跨境电商商品销量/需求预测的基线模型代码、特征工程脚本和评估脚本。可以直接用于仓库的 scripts/ 目录并按需调整数据字段和超参。

快速开始

1. 安装依赖

```bash
pip install -r requirements.txt
```

2. 数据格式

输入 CSV 最小字段：date, sku, units_sold, price。日期格式为 YYYY-MM-DD。

3. 运行示例流程

- 特征工程：
  python3 scripts/feature_engineering.py data/raw.csv data/processed.csv

- 训练模型：
  python3 scripts/forecast_lightgbm.py data/processed.csv models/lgb_model.joblib --horizon 14

- 评估：
  python3 scripts/evaluate.py predictions.csv

文件说明

- scripts/feature_engineering.py — 时间特征、滞后特征与滚动统计生成脚本
- scripts/forecast_lightgbm.py — LightGBM 全局模型训练与保存
- scripts/evaluate.py — 常用指标（MAPE / RMSE / sMAPE）
