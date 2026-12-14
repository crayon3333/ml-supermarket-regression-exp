# stage2 — 销售金额预测：超参调优与场景攻坚

《机器学习》期末项目 第八组 · 阶段二。

数据：超市休闲食品销售流水 49,994 行 × 9 列，目标为单笔销售金额；19 个建模特征、8:2 划分（seed=42），指标 RMSE / MAE / R²。

## 文件

- `common.py`：数据加载、19 维特征工程、划分、评估
- `run_stage2.py`：全部实验，四段式 `tune` / `scenB` / `scenD` / `robust`
- `metrics.json`：以上实验的全部指标（报告里每个数字的来源）

## 运行

```bash
python -u run_stage2.py tune     # Optuna 150 次、5 折 CV，约 5 分钟
python -u run_stage2.py scenB    # 场景 B：非线性 / 高维
python -u run_stage2.py scenD    # 场景 D：SHAP 归因
python -u run_stage2.py robust   # 跨期稳健性
```

各段按顺序执行，后段读取前段产出的 `metrics_part*.json`。
原始数据用环境变量 `SALES_XLSX` 指定，缓存用 `SALES_CACHE`（默认 `cache/sales.csv`）。

## 主要结果

| 模型 | 调优前 | 调优后 |
|---|---|---|
| XGBoost | R² 0.99984 / RMSE 13.49 元 | R² 0.99995 / RMSE **7.76 元** |
| 线性回归 | R² 0.89656 / RMSE 340.37 元 | R² **1.00000** / RMSE ≈2.7×10⁻⁸ 元（degree=2、α=1e-6） |

结论：瓶颈在特征表达而非模型容量。二阶多项式含 `数量 × 单价` 项，而金额本就是二者相乘，故线性模型补上交叉项即可精确；XGBoost 只能切矩形区域取常数，调优后仍停在 7.76 元，属逼近误差。跨期划分为 R² 0.99995 / RMSE 7.62 元。

注意：R²=1.0 只说明模型学到了这条恒等式，不代表能预测未来客流与销量。