# -*- coding: utf-8 -*-
"""
stage2/common.py
数据加载 / 特征工程 / 划分 / 评估 —— 阶段二模块化重构的公共层。
与阶段一（stage1/run_stage1.py）保持同一套特征口径：19 个建模特征、8:2 划分、seed=42。
"""
import os
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
# 原始数据路径：默认取本机桌面上的 xlsx，可用环境变量 SALES_XLSX 覆盖
RAW = os.environ.get("SALES_XLSX", r"C:\Users\Administrator\Desktop\超市休闲食品销售流水_原始数据.xlsx")
# 首次读 xlsx 后缓存为 csv 加速，默认放在 stage2/cache/ 下（该目录不入库）
CACHE = os.environ.get("SALES_CACHE", os.path.join(HERE, "cache", "sales.csv"))
TARGET = "销售金额"
SEED = 42

CUST_ORDER = {"儿童": 0, "青少年": 1, "成人家庭": 2, "中老年": 3}


def load_raw(path: str = RAW) -> pd.DataFrame:
    """读原始 xlsx；首次读取后缓存为 csv（xlsx 解析慢，后续各模块复用缓存）。"""
    import os
    if os.path.exists(CACHE):
        df = pd.read_csv(CACHE, parse_dates=["销售日期"])
    else:
        os.makedirs(os.path.dirname(CACHE), exist_ok=True)
        df = pd.read_excel(path)
        df["销售日期"] = pd.to_datetime(df["销售日期"])
        df.to_csv(CACHE, index=False, encoding="utf-8-sig")
    df["销售日期"] = pd.to_datetime(df["销售日期"])
    return df


def build_features(df: pd.DataFrame, cat_price_map: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """19 维特征矩阵：数值 7（数量/单价/月份/星期/是否周末/类别均价/客群序数）+ 独热 12（类别7 + 区域5）。"""
    out = pd.DataFrame(index=df.index)
    out["销售数量"] = df["销售数量"].astype(float)
    out["单价"] = df["单价"].astype(float)
    out["销售月份"] = df["销售日期"].dt.month
    out["星期"] = df["销售日期"].dt.weekday
    out["是否周末"] = (df["销售日期"].dt.weekday >= 5).astype(int)
    out["客群序数"] = df["客户群体"].map(CUST_ORDER).astype(float)

    if cat_price_map is None:  # 训练集：生成类别均价映射
        cat_price_map = df.groupby("商品类别")["单价"].mean().to_dict()
    out["类别均价"] = df["商品类别"].map(cat_price_map).astype(float)

    cat_d = pd.get_dummies(df["商品类别"], prefix="类别", dtype=float)
    reg_d = pd.get_dummies(df["销售区域"], prefix="区域", dtype=float)
    out = pd.concat([out, cat_d, reg_d], axis=1)
    return out, cat_price_map


def align_columns(X_tr: pd.DataFrame, X_te: pd.DataFrame):
    """测试集补/裁列，保证与训练集列完全一致（独热编码对齐）。"""
    X_te = X_te.reindex(columns=X_tr.columns, fill_value=0.0)
    return X_tr, X_te


def make_split(df: pd.DataFrame):
    """阶段一同一划分：8:2、random_state=42、不分层（回归）。"""
    tr, te = train_test_split(df, test_size=0.2, random_state=SEED, shuffle=True)
    return tr, te


def make_time_split(df: pd.DataFrame, quantile: float = 0.8):
    """跨期划分：按销售日期排序，前 80% 训练 / 后 20% 测试。"""
    d = df.sort_values("销售日期")
    cut = int(len(d) * quantile)
    return d.iloc[:cut], d.iloc[cut:]


def zscore_fit(X_tr: pd.DataFrame):
    mu = X_tr.mean()
    sd = X_tr.std(ddof=0).replace(0, 1.0)
    return mu, sd


def zscore_apply(X: pd.DataFrame, mu, sd):
    return (X - mu) / sd


def evaluate(y_true, y_pred) -> dict:
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    hi = y_true >= np.quantile(y_true, 0.8)  # 真实金额前 20% 高额区间
    return {
        "R2": float(r2_score(y_true, y_pred)),
        "RMSE": rmse,
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE_hi20": float(np.sqrt(mean_squared_error(y_true[hi], y_pred[hi]))),
        "bias_hi20": float(np.mean(y_pred[hi] - y_true[hi])),
    }


def timed_fit_predict(fit_fn, predict_fn, X_tr, y_tr, X_te, repeat=3):
    t0 = time.perf_counter()
    model = fit_fn(X_tr, y_tr)
    t_train = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(repeat):
        pred = predict_fn(model, X_te)
    t_pred = (time.perf_counter() - t0) / repeat
    return model, pred, t_train, t_pred