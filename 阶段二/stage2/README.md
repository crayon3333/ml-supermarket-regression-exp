# stage2 — 销售金额预测：模型调优与场景攻坚

《机器学习》课程期末项目 第八组 · 阶段二过程性报告配套代码。

数据：超市休闲食品销售流水 49,994 行 × 9 列（2025-07-01 ~ 2025-12-31），目标变量为**单笔销售金额**，19 个建模特征、8:2 划分、seed=42，评估指标 RMSE / MAE / R²。

## 文件

| 文件 | 作用 |
|---|---|
| `common.py` | 数据加载、19 维特征工程、划分、评估（与阶段一同口径） |
| `run_stage2.py` | 主实验，四段式：`tune`（Optuna 调优）→ `scenB`（非线性/高维）→ `scenD`（SHAP 白化）→ `robust`（跨期稳健性） |
| `make_figs2.py` | 生成 fig3 / fig5 / fig6 等精修图（需先跑完 tune 与 scenD） |
| `fill_stage2_report.py` | 按课程模板填写报告：8 张表 + 6 张图，数字全部从 `metrics.json` 注入 |
| `_check_baseline.py` | 复现阶段一基线（校验环境与数据口径一致） |
| `metrics.json` | 全部实验指标（报告里每个数字的来源） |
| `force_meta.json` | fig6 瀑布图所需的分项 SHAP 元数据 |
| `figs/` | 6 张成图 |
| `*.log` | 四段实验的运行日志 |

## 运行

```bash
# 依赖：pandas 3.1.2 / scikit-learn 1.10.0 / xgboost 3.4.1 / optuna 5.1.0 / shap 0.54.1 / matplotlib 3.11.2
python -u run_stage2.py tune     # 150 次 TPE，5 折 CV，约 5 分钟
python -u run_stage2.py scenB    # 场景 B
python -u run_stage2.py scenD    # 场景 D（SHAP）
python -u run_stage2.py robust   # 跨期稳健性
python -u make_figs2.py          # 出图（会重训调优后模型并重算 SHAP）
python -u fill_stage2_report.py  # 填模板，需 STAGE2_TPL 指向课程模板
```

数据路径可用环境变量覆盖：`SALES_XLSX`（原始 xlsx）、`SALES_CACHE`（csv 缓存，默认 `stage2/cache/sales.csv`）、`STAGE2_TPL`（报告模板）、`STAGE2_OUT`（输出 docx）。

各段依赖上一段产出的 `metrics_part*.json`，按上面顺序执行；单独重跑某段前先把该段的中间结果留着。

## 主要结果

| 模型 | 调优前 | 调优后 |
|---|---|---|
| XGBoost | R² 0.99984 / RMSE 13.49 元 | R² 0.99995 / RMSE **7.76 元**（−42.4%） |
| 线性回归 | R² 0.89656 / RMSE 340.37 元 | R² **1.00000** / RMSE ≈2.7×10⁻⁸ 元（degree=2、α=1e-6） |

结论：本数据的瓶颈在**特征表达**而非模型容量。二阶多项式里含 `数量 × 单价` 项，而金额本就是二者相乘，所以线性模型补上交叉项后精确；XGBoost 只能切矩形区域取常数，调优后仍停在 7.76 元，属逼近误差。跨期划分（7-01~11-25 训练 / 11-25~12-31 测试）R² 0.99995 / RMSE 7.62 元，与随机划分几乎一致。

注意：R²=1.0 只说明模型学会了这条恒等式，不代表能预测未来客流与销量；上线建议以"线性 + 二阶交叉项"为主、XGBoost 作稳健备选。