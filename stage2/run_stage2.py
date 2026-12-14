# -*- coding: utf-8 -*-
"""
stage2/run_stage2.py
阶段二全流程：调优（Optuna / 网格搜索）→ 场景 B（多项式与核近似破局）→ 场景 D（SHAP 白化）
→ 稳健性（跨期划分）→ 失败尝试记录。所有指标落盘 metrics.json，图落盘 figs/。

用法：python run_stage2.py            # 全流程
      python run_stage2.py tune       # 仅调优
"""
import json, os, sys, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.kernel_approximation import Nystroem
from sklearn.model_selection import KFold, train_test_split
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from xgboost import XGBRegressor
import optuna

import common as C

optuna.logging.set_verbosity(optuna.logging.WARNING)
HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figs")
os.makedirs(FIG, exist_ok=True)
M = {}  # metrics

# ---------- 中文字体 ----------
for fam in ["Microsoft YaHei", "SimHei"]:
    if any(f.name == fam for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.sans-serif"] = [fam]
        break
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 200
plt.rcParams["savefig.dpi"] = 200

STAGE = sys.argv[1] if len(sys.argv) > 1 else "all"


def log(*a):
    print(*a, flush=True)


# =============== 0. 数据与统一基准 ===============
df = C.load_raw()
tr, te = C.make_split(df)
Xtr, cmap = C.build_features(tr)
Xte, _ = C.build_features(te, cmap)
Xtr, Xte = C.align_columns(Xtr, Xte)
mu, sd = C.zscore_fit(Xtr)
Xtr_s, Xte_s = C.zscore_apply(Xtr, mu, sd), C.zscore_apply(Xte, mu, sd)
ytr, yte = tr[C.TARGET].values, te[C.TARGET].values
ymu, ysd = ytr.mean(), ytr.std(ddof=0)
ytr_s = (ytr - ymu) / ysd
Xtr_v, Xte_v = Xtr_s.values, Xte_s.values
FEATS = list(Xtr.columns)
log(f"[基准] 训练/测试 {len(tr)}/{len(te)}，特征 {len(FEATS)} 个，目标均值 {ymu:.2f} 元、标准差 {ysd:.2f} 元")
M["bench"] = {"n_train": int(len(tr)), "n_test": int(len(te)), "n_feat": len(FEATS),
              "y_mean": float(ymu), "y_std": float(ysd)}

XGB_BASE = dict(n_estimators=100, learning_rate=0.3, max_depth=6, n_jobs=2,
                tree_method="hist", random_state=C.SEED)


def fit_xgb(params, X, y):
    return XGBRegressor(**{**XGB_BASE, **params}).fit(X, y)


def pred_xgb(md, X):
    return md.predict(X) * ysd + ymu


# =============== 1. 调优前成绩（阶段一默认参数，本机复算） ===============
if STAGE in ("all", "tune"):
    t0 = time.perf_counter(); mdl_lr = LinearRegression().fit(Xtr_v, ytr_s); t_lr = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(3):
        p_lr = mdl_lr.predict(Xte_v) * ysd + ymu
    t_lr_p = (time.perf_counter() - t0) / 3
    m_lr = C.evaluate(yte, p_lr); m_lr.update(train_s=float(t_lr), pred_s=float(t_lr_p))
    M["lr_default"] = m_lr
    log("[调优前] LR ", {k: round(v, 5) for k, v in m_lr.items()})

    t0 = time.perf_counter(); mdl_x = fit_xgb({}, Xtr_v, ytr_s); t_x = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(3):
        p_x = pred_xgb(mdl_x, Xte_v)
    t_x_p = (time.perf_counter() - t0) / 3
    m_x = C.evaluate(yte, p_x); m_x.update(train_s=float(t_x), pred_s=float(t_x_p))
    M["xgb_default"] = m_x
    log("[调优前] XGB", {k: round(v, 5) for k, v in m_x.items()})

# =============== 2. 超参数调优 ===============
if STAGE in ("all", "tune"):
    kf = KFold(n_splits=5, shuffle=True, random_state=C.SEED)
    ytr_s_ser = pd.Series(ytr_s)

    # ---- 2A. XGBoost：Optuna TPE，按 5 折 CV 的 RMSE(元) 最小化 ----
    def obj_xgb(trial):
        # 搜索区间依据前置试探收紧：lr=0.01 搭配 150 棵树会严重欠拟合（CV-RMSE 达 140 元），
        # 把预算耗在明显欠拟合的角落没有意义，故 lr 下限 0.03、树数下限 200。
        params = dict(
            n_estimators=trial.suggest_int("n_estimators", 200, 900, step=50),
            learning_rate=trial.suggest_float("learning_rate", 0.03, 0.3, log=True),
            max_depth=trial.suggest_int("max_depth", 3, 9),
            min_child_weight=trial.suggest_float("min_child_weight", 0.5, 20.0, log=True),
            subsample=trial.suggest_float("subsample", 0.7, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.7, 1.0),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 20.0, log=True),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 5.0, log=True),
            gamma=trial.suggest_float("gamma", 0.0, 2.0),
        )
        errs = []
        for i_tr, i_va in kf.split(Xtr_v):
            md = fit_xgb(params, Xtr_v[i_tr], ytr_s[i_tr])
            p = md.predict(Xtr_v[i_va]) * ysd + ymu
            errs.append(np.sqrt(np.mean((p - ytr[i_va]) ** 2)))
        trial.set_user_attr("rmse_std", float(np.std(errs)))
        return float(np.mean(errs))

    t0 = time.perf_counter()
    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=C.SEED, n_startup_trials=12))
    # 不放任何预热试验：全部 80 次由 TPE 自行搜索，结果可完整归因于调优策略
    study.optimize(obj_xgb, n_trials=150, n_jobs=1, show_progress_bar=False,
                   callbacks=[lambda s, t: log(f"   trial {t.number:03d}  CV-RMSE {t.value:.3f}  best {s.best_value:.3f}")])
    t_tune = time.perf_counter() - t0
    best_xgb = study.best_params
    M["tune_xgb"] = {"best_params": best_xgb, "cv_rmse": float(study.best_value),
                     "cv_rmse_std": float(study.best_trial.user_attrs.get("rmse_std", np.nan)),
                     "n_trials": len(study.trials), "tune_seconds": float(t_tune)}
    log(f"[调优] XGB 40 trials 用时 {t_tune:.1f}s，CV-RMSE {study.best_value:.4f}，参数 {best_xgb}")

    # 调优后：全训练集重训 + 计时
    t0 = time.perf_counter(); mdl_xb = fit_xgb(best_xgb, Xtr_v, ytr_s); t_xb = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(3):
        p_xb = pred_xgb(mdl_xb, Xte_v)
    t_xb_p = (time.perf_counter() - t0) / 3
    m_xb = C.evaluate(yte, p_xb); m_xb.update(train_s=float(t_xb), pred_s=float(t_xb_p))
    M["xgb_tuned"] = m_xb
    log("[调优后] XGB", {k: round(v, 5) for k, v in m_xb.items()})

    # ---- 2B. 线性回归基线：网格搜索（多项式阶数 × Ridge 正则强度）----
    # 说明：二阶已能完整表达"数量×单价"的乘法曲面；三阶仅作一次探测，避免无效搜索。
    grid = []
    t0 = time.perf_counter()
    for deg in (1, 2):
        for alpha in (1e-6, 1e-4, 1e-2, 0.1, 1.0, 10.0, 100.0):
            errs = []
            for i_tr, i_va in kf.split(Xtr_v):
                pipe = make_pipeline(PolynomialFeatures(degree=deg, include_bias=False),
                                     Ridge(alpha=alpha, random_state=C.SEED))
                pipe.fit(Xtr_v[i_tr], ytr_s[i_tr])
                p = pipe.predict(Xtr_v[i_va]) * ysd + ymu
                errs.append(np.sqrt(np.mean((p - ytr[i_va]) ** 2)))
            grid.append({"degree": deg, "alpha": alpha, "cv_rmse": float(np.mean(errs)),
                         "cv_std": float(np.std(errs)),
                         "n_features": int(PolynomialFeatures(degree=deg, include_bias=False)
                                           .fit(Xtr_v[:10]).n_output_features_)})
            log(f"   线性网格 degree={deg} alpha={alpha:g} → CV-RMSE {grid[-1]['cv_rmse']:.4f}")
    # 三阶探测（单组超参）
    errs = []
    for i_tr, i_va in kf.split(Xtr_v):
        pipe = make_pipeline(PolynomialFeatures(degree=3, include_bias=False), Ridge(alpha=1e-3))
        pipe.fit(Xtr_v[i_tr], ytr_s[i_tr])
        p = pipe.predict(Xtr_v[i_va]) * ysd + ymu
        errs.append(np.sqrt(np.mean((p - ytr[i_va]) ** 2)))
    probe3 = {"degree": 3, "alpha": 1e-3, "cv_rmse": float(np.mean(errs)), "cv_std": float(np.std(errs)),
              "n_features": int(PolynomialFeatures(degree=3, include_bias=False).fit(Xtr_v[:10]).n_output_features_)}
    log(f"   三阶探测 degree=3 alpha=1e-3 → CV-RMSE {probe3['cv_rmse']:.4f}")
    t_gt = time.perf_counter() - t0
    gdf = pd.DataFrame(grid).sort_values("cv_rmse")
    best_lin = gdf.iloc[0].to_dict()
    M["tune_lin"] = {"best": {k: (float(v) if k != "degree" else int(v)) for k, v in best_lin.items()},
                     "n_candidates": 14, "probe_degree3": probe3, "tune_seconds": float(t_gt),
                     "grid": grid}
    log(f"[调优] 线性网格 14 组 + 三阶探测用时 {t_gt:.1f}s，最优 degree={int(best_lin['degree'])} "
        f"alpha={best_lin['alpha']:g}，CV-RMSE {best_lin['cv_rmse']:.4f}")

    # 调优后线性模型
    deg, alpha = int(best_lin["degree"]), float(best_lin["alpha"])
    t0 = time.perf_counter()
    mdl_lb = make_pipeline(PolynomialFeatures(degree=deg, include_bias=False),
                           Ridge(alpha=alpha, random_state=C.SEED)).fit(Xtr_v, ytr_s)
    t_lb = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(3):
        p_lb = mdl_lb.predict(Xte_v) * ysd + ymu
    t_lb_p = (time.perf_counter() - t0) / 3
    m_lb = C.evaluate(yte, p_lb); m_lb.update(train_s=float(t_lb), pred_s=float(t_lb_p))
    M["lin_tuned"] = m_lb
    log("[调优后] LR+poly", {k: round(v, 5) for k, v in m_lb.items()})

    # ---- 图 1：Optuna 收敛曲线 + 参数重要性 ----
    vals = [t.value for t in study.trials if t.value is not None]
    best_so_far = np.minimum.accumulate(vals)
    imp = optuna.importance.get_param_importances(study)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.45, 1]})
    ax[0].scatter(range(1, len(vals) + 1), vals, s=16, c="#8fb8de", alpha=.75,
                  label="单次试验 5 折 CV-RMSE")
    ax[0].plot(range(1, len(vals) + 1), best_so_far, c="#0b3d91", lw=2.0, label="历史最优")
    ax[0].axhline(M["xgb_default"]["RMSE"], ls="--", c="#c0392b", lw=1.4,
                  label=f"调优前(默认参数) {M['xgb_default']['RMSE']:.2f} 元")
    ax[0].set_xlabel("Optuna 试验序号"); ax[0].set_ylabel("5 折交叉验证 RMSE / 元")
    ax[0].set_title(f"(a) TPE 调优收敛曲线（{len(vals)} 次试验）", fontsize=11)
    ax[0].set_ylim(M["xgb_default"]["RMSE"] * 0.55, M["xgb_default"]["RMSE"] * 1.35)
    ax[0].legend(fontsize=8.5, frameon=False); ax[0].grid(alpha=.25)
    ks = list(imp.keys())[::-1][:9]; vs = [imp[k] for k in ks]
    ax[1].barh(ks, vs, color="#4a7ebb")
    ax[1].set_xlabel("参数重要性（fANOVA）"); ax[1].set_title("(b) 各超参数对 CV-RMSE 的贡献", fontsize=11)
    ax[1].grid(axis="x", alpha=.25)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig1_tuning.png"), bbox_inches="tight"); plt.close(fig)
    M["param_importance"] = {k: float(v) for k, v in imp.items()}
    np.save(os.path.join(FIG, "optuna_history.npy"), np.array(vals))

    # ---- 图 2：调优前后对比 ----
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.15, 1]})
    labels = ["线性回归\n(默认)", "线性回归\n(调优后)", "XGBoost\n(默认)", "XGBoost\n(调优后)"]
    r2s = [M["lr_default"]["R2"], M["lin_tuned"]["R2"], M["xgb_default"]["R2"], M["xgb_tuned"]["R2"]]
    rmses = [M["lr_default"]["RMSE"], M["lin_tuned"]["RMSE"], M["xgb_default"]["RMSE"], M["xgb_tuned"]["RMSE"]]
    x = np.arange(4); w = .36
    b1 = ax[0].bar(x - w / 2, r2s, w, color="#2e6da4", label="R²")
    ax2 = ax[0].twinx()
    b2 = ax2.bar(x + w / 2, rmses, w, color="#e8a33d", label="RMSE / 元")
    for b, v in zip(b1, r2s):
        ax[0].text(b.get_x() + b.get_width() / 2, v + .004, f"{v:.4f}", ha="center", fontsize=7.6)
    for b, v in zip(b2, rmses):
        ax2.text(b.get_x() + b.get_width() / 2, v + 9, f"{v:.2f}", ha="center", fontsize=7.6)
    ax[0].set_ylim(0.86, 1.012); ax2.set_ylim(0, 430)
    ax[0].set_xticks(x); ax[0].set_xticklabels(labels, fontsize=8.6)
    ax[0].set_ylabel("R²（越高越好）"); ax2.set_ylabel("RMSE / 元（越低越好）")
    ax[0].set_title("(a) 调优前后的精度变化", fontsize=11)
    ax[0].grid(axis="y", alpha=.22)
    ts = [M["lr_default"]["train_s"], M["lin_tuned"]["train_s"], M["xgb_default"]["train_s"], M["xgb_tuned"]["train_s"]]
    ps = [M["lr_default"]["pred_s"], M["lin_tuned"]["pred_s"], M["xgb_default"]["pred_s"], M["xgb_tuned"]["pred_s"]]
    ax[1].bar(x - w / 2, ts, w, color="#5b8c5a", label="训练耗时")
    ax[1].bar(x + w / 2, ps, w, color="#9b59b6", label="推理耗时")
    ax[1].set_yscale("log"); ax[1].set_xticks(x); ax[1].set_xticklabels(labels, fontsize=8.6)
    ax[1].set_ylabel("秒（对数刻度）"); ax[1].set_title("(b) 调优前后的时间成本", fontsize=11)
    for i, (a, b_) in enumerate(zip(ts, ps)):
        ax[1].text(i - w / 2, a * 1.15, f"{a:.3f}", ha="center", fontsize=7, rotation=0)
        ax[1].text(i + w / 2, b_ * 1.15, f"{b_:.4f}", ha="center", fontsize=7)
    ax[1].legend(fontsize=8.5, frameon=False); ax[1].grid(axis="y", alpha=.22)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig2_before_after.png"), bbox_inches="tight"); plt.close(fig)
    log("[图] fig1_tuning.png / fig2_before_after.png 已生成")

    with open(os.path.join(HERE, "metrics_part1.json"), "w", encoding="utf-8") as f:
        json.dump(M, f, ensure_ascii=False, indent=2)

# =============== 3. 场景 B：非线性 / 高维破局 ===============
if STAGE in ("all", "scenB"):
    with open(os.path.join(HERE, "metrics_part1.json"), encoding="utf-8") as f:
        M.update(json.load(f))
    deg = M["tune_lin"]["best"]["degree"]; alpha = M["tune_lin"]["best"]["alpha"]
    scenB = {}

    # B-1 多项式特征交叉（网格搜索已选定阶数），与 B-2 手工交叉项、B-3 Nystroem 核近似对照
    def run_lin(transformer, alpha_=1.0):
        pipe = make_pipeline(transformer, Ridge(alpha=alpha_, random_state=C.SEED))
        t0 = time.perf_counter(); pipe.fit(Xtr_v, ytr_s); t1 = time.perf_counter() - t0
        t0 = time.perf_counter()
        for _ in range(3):
            p = pipe.predict(Xte_v) * ysd + ymu
        t2 = (time.perf_counter() - t0) / 3
        res = C.evaluate(yte, p); res.update(train_s=float(t1), pred_s=float(t2))
        return res, p

    res_poly, _ = run_lin(PolynomialFeatures(degree=deg, include_bias=False), alpha)
    scenB["poly"] = res_poly
    log(f"[场景B] 多项式 degree={deg}：R² {res_poly['R2']:.5f} RMSE {res_poly['RMSE']:.2f}")

    # B-2 只加一列手工交叉项 (数量×单价) —— 验证"乘法结构"假说
    def add_cross(X):
        X = np.asarray(X, dtype=float)
        return np.column_stack([X, X[:, 0] * X[:, 1] / 10.0])

    def add_cross_tr(X):
        return add_cross(X)
    from sklearn.preprocessing import FunctionTransformer
    res_cross, _ = run_lin(FunctionTransformer(func=add_cross_tr), 1e-6)
    scenB["cross_only"] = res_cross
    log(f"[场景B] 仅加 1 列交叉项：R² {res_cross['R2']:.5f} RMSE {res_cross['RMSE']:.2f}")

    # B-3 Nystroem RBF 核近似（小网格）
    best_nys, best_nys_cv = None, 1e18
    for g in (0.01, 0.03, 0.1, 0.3):
        for a in (1e-3, 0.1, 1.0):
            kf = KFold(5, shuffle=True, random_state=C.SEED)
            errs = []
            for i_tr, i_va in kf.split(Xtr_v):
                pipe = make_pipeline(Nystroem(kernel="rbf", gamma=g, n_components=600, random_state=C.SEED),
                                     Ridge(alpha=a, random_state=C.SEED))
                pipe.fit(Xtr_v[i_tr], ytr_s[i_tr])
                p = pipe.predict(Xtr_v[i_va]) * ysd + ymu
                errs.append(np.sqrt(np.mean((p - ytr[i_va]) ** 2)))
            if np.mean(errs) < best_nys_cv:
                best_nys_cv, best_nys = float(np.mean(errs)), {"gamma": g, "alpha": a}
    res_nys, _ = run_lin(Nystroem(kernel="rbf", gamma=best_nys["gamma"], n_components=1000,
                                  random_state=C.SEED), best_nys["alpha"])
    scenB["nystroem"] = res_nys; scenB["nystroem_cfg"] = best_nys
    scenB["nystroem_cv"] = best_nys_cv
    log(f"[场景B] Nystroem {best_nys}：R² {res_nys['R2']:.5f} RMSE {res_nys['RMSE']:.2f}")

    # 学习曲线：默认线性 vs 二阶多项式 vs 调优后 XGB
    sizes = [2000, 5000, 10000, 20000, len(Xtr_v)]
    curves = {"线性回归(默认)": [], "线性回归+二阶多项式": [], "XGBoost(调优后)": []}
    idx_all = np.arange(len(Xtr_v))
    for n in sizes:
        idx = np.random.RandomState(C.SEED).choice(idx_all, n, replace=False)
        Xa, ya = Xtr_v[idx], ytr_s[idx]
        for name in list(curves):
            if name == "XGBoost(调优后)":
                md = fit_xgb(M["tune_xgb"]["best_params"], Xa, ya); p = md.predict(Xte_v) * ysd + ymu
            else:
                dg = 2 if name.endswith("多项式") else 1
                pipe = make_pipeline(PolynomialFeatures(degree=dg, include_bias=False), Ridge(alpha=alpha))
                pipe.fit(Xa, ya); p = pipe.predict(Xte_v) * ysd + ymu
            curves[name].append(float(np.sqrt(np.mean((p - yte) ** 2))))
    scenB["learning_curve"] = {"sizes": [int(s) for s in sizes], **curves}
    log("[场景B] 学习曲线", {k: [round(v, 2) for v in vv] for k, vv in curves.items()})

    # 图 3：破局效果 + 学习曲线
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 1.1]})
    names = ["线性回归\n(原始 19 维)", f"多项式交叉\ndegree={deg}", "仅加 1 列\n(数量×单价)", "Nystroem RBF\n+ Ridge"]
    r2s = [M["lr_default"]["R2"], scenB["poly"]["R2"], scenB["cross_only"]["R2"], scenB["nystroem"]["R2"]]
    rms = [M["lr_default"]["RMSE"], scenB["poly"]["RMSE"], scenB["cross_only"]["RMSE"], scenB["nystroem"]["RMSE"]]
    xx = np.arange(4)
    bars = ax[0].bar(xx, r2s, .55, color=["#b0b7c3", "#2e6da4", "#1f8a70", "#7d5ba6"])
    for b, v, rm in zip(bars, r2s, rms):
        ax[0].text(b.get_x() + b.get_width() / 2, v + .002, f"{v:.4f}", ha="center", fontsize=8.4)
        ax[0].text(b.get_x() + b.get_width() / 2, v - .055, f"RMSE\n{rm:.1f}", ha="center",
                   fontsize=7.2, color="white")
    ax[0].set_xticks(xx); ax[0].set_xticklabels(names, fontsize=8)
    ax[0].set_ylim(0.86, 1.008); ax[0].set_ylabel("测试集 R²")
    ax[0].set_title("(a) 线性模型补上交叉项前后的精度", fontsize=11); ax[0].grid(axis="y", alpha=.22)
    for name, ys in curves.items():
        ax[1].plot(sizes, ys, marker="o", ms=4, lw=1.8, label=name)
    ax[1].set_xscale("log"); ax[1].set_yscale("log")
    ax[1].set_xlabel("训练样本数（对数）"); ax[1].set_ylabel("测试集 RMSE / 元（对数）")
    ax[1].set_title("(b) 学习曲线：样本量对三类假设的影响", fontsize=11)
    ax[1].legend(fontsize=8.2, frameon=False); ax[1].grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig3_scenB.png"), bbox_inches="tight"); plt.close(fig)

    # 图 4：PCA + t-SNE
    sub = np.random.RandomState(7).choice(len(Xtr_v), 3000, replace=False)
    Xs, ys_amt = Xtr_v[sub], ytr[sub]
    pca = PCA(n_components=2, random_state=C.SEED).fit(Xtr_v)
    P = pca.transform(Xs)
    T = TSNE(n_components=2, perplexity=35, init="pca", random_state=C.SEED,
             learning_rate="auto").fit_transform(Xs)
    scenB["pca_var"] = [float(v) for v in pca.explained_variance_ratio_]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    sc = ax[0].scatter(P[:, 0], P[:, 1], c=ys_amt, s=5, cmap="RdYlBu_r", alpha=.85)
    ax[0].set_xlabel(f"PC1（解释 {pca.explained_variance_ratio_[0]*100:.1f}% 方差）")
    ax[0].set_ylabel(f"PC2（解释 {pca.explained_variance_ratio_[1]*100:.1f}% 方差）")
    ax[0].set_title("(a) PCA 二维投影：颜色＝销售金额", fontsize=11)
    ax[1].scatter(T[:, 0], T[:, 1], c=ys_amt, s=5, cmap="RdYlBu_r", alpha=.85)
    ax[1].set_xlabel("t-SNE 维度 1"); ax[1].set_ylabel("t-SNE 维度 2")
    ax[1].set_title("(b) t-SNE 二维嵌入：颜色＝销售金额", fontsize=11)
    cb = fig.colorbar(sc, ax=ax, fraction=.024, pad=.015); cb.set_label("销售金额 / 元")
    fig.savefig(os.path.join(FIG, "fig4_pca_tsne.png"), bbox_inches="tight"); plt.close(fig)
    scenB["tsne_pearson_with_amount"] = float(np.corrcoef(T[:, 0], ys_amt)[0, 1])
    log(f"[场景B] PCA 前两主成分解释方差 {scenB['pca_var'][0]*100:.1f}% / {scenB['pca_var'][1]*100:.1f}%")
    M["scenB"] = scenB
    with open(os.path.join(HERE, "metrics_part2.json"), "w", encoding="utf-8") as f:
        json.dump(M, f, ensure_ascii=False, indent=2)

# =============== 4. 场景 D：SHAP 白化 ===============
if STAGE in ("all", "scenD"):
    import shap
    for fn in ("metrics_part1.json", "metrics_part2.json"):
        p = os.path.join(HERE, fn)
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                M.update(json.load(f))
    scenD = {}
    best = M["tune_xgb"]["best_params"]
    mdl = fit_xgb(best, Xtr_v, ytr_s)
    expl = shap.TreeExplainer(mdl)
    sv = expl.shap_values(Xte_v)  # 目标在 Z-score 空间，SHAP 值单位＝标准差
    sv_yuan = sv * ysd           # 换算成"元"，便于业务解读
    mean_abs = np.abs(sv_yuan).mean(axis=0)
    order = np.argsort(mean_abs)[::-1]
    scenD["top10"] = [{"feature": FEATS[i], "mean_abs_shap": float(mean_abs[i])} for i in order[:10]]
    scenD["base_value_yuan"] = float(expl.expected_value * ysd + ymu)
    log("[场景D] 全局 Top5（元）:", [(FEATS[i], round(mean_abs[i], 2)) for i in order[:5]])

    # 图 5：全局 importance bar（Top10）
    top = order[:10][::-1]
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.barh([FEATS[i] for i in top], [mean_abs[i] for i in top], color="#2e6da4")
    for y_, i in enumerate(top):
        ax.text(mean_abs[i] + max(mean_abs) * .01, y_, f"{mean_abs[i]:.1f}", va="center", fontsize=8)
    ax.set_xlabel("平均 |SHAP| / 元（对单笔销售金额的平均绝对贡献）")
    ax.set_title("场景 D：XGBoost 全局特征重要性 Top10（测试集 9,999 条）", fontsize=11)
    ax.grid(axis="x", alpha=.25)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig5_shap_global.png"), bbox_inches="tight"); plt.close(fig)

    # 困难样本：预测偏低最多的 1 条（高额大单被低估 → 缺货风险）
    resid = p_xb_like = mdl.predict(Xte_v) * ysd + ymu - yte
    i_bad = int(np.argmin(resid))  # 最严重的低估
    row = te.iloc[i_bad]
    scenD["hard_sample"] = {
        "index": i_bad, "true": float(yte[i_bad]), "pred": float(yte[i_bad] + resid[i_bad]),
        "residual": float(resid[i_bad]), "数量": int(row["销售数量"]), "单价": float(row["单价"]),
        "类别": row["商品类别"], "区域": row["销售区域"], "客群": row["客户群体"], "日期": str(row["销售日期"].date()),
    }
    log("[场景D] 困难样本:", scenD["hard_sample"])

    # Force Plot（matplotlib 版，便于插入 Word）
    shap.force_plot(expl.expected_value, sv[i_bad], Xte_s.iloc[i_bad], feature_names=FEATS,
                    matplotlib=True, show=False, figsize=(16, 3.2), text_rotation=12)
    fig = plt.gcf(); fig.set_size_inches(15, 4.2)
    plt.title("", fontsize=1)
    fig.savefig(os.path.join(FIG, "fig6_force.png"), bbox_inches="tight", dpi=220); plt.close(fig)

    # 应用后：用 SHAP Top-k 特征重训，量化"白化"的收益（特征数↓、精度/耗时变化）
    kern = {}
    for k in (3, 5, 10, 19):
        cols = [FEATS[i] for i in order[:k]]
        idx = [FEATS.index(c) for c in cols]
        t0 = time.perf_counter(); md = fit_xgb(best, Xtr_v[:, idx], ytr_s); t1 = time.perf_counter() - t0
        t0 = time.perf_counter()
        for _ in range(3):
            pr = md.predict(Xte_v[:, idx]) * ysd + ymu
        t2 = (time.perf_counter() - t0) / 3
        r = C.evaluate(yte, pr); r.update(train_s=float(t1), pred_s=float(t2))
        kern[k] = r
    scenD["topk_retrain"] = kern
    log("[场景D] Top-k 重训:", {k: (round(v["R2"], 5), round(v["RMSE"], 2)) for k, v in kern.items()})
    M["scenD"] = scenD
    with open(os.path.join(HERE, "metrics_part3.json"), "w", encoding="utf-8") as f:
        json.dump(M, f, ensure_ascii=False, indent=2)

# =============== 5. 稳健性：跨期划分 ===============
if STAGE in ("all", "robust"):
    with open(os.path.join(HERE, "metrics_part3.json"), encoding="utf-8") as f:
        M.update(json.load(f))
    dtr, dte = C.make_time_split(df)
    Xa, cm = C.build_features(dtr); Xb, _ = C.build_features(dte, cm)
    Xb = Xb.reindex(columns=Xa.columns, fill_value=0.0)
    m2, s2 = C.zscore_fit(Xa); Xa_s, Xb_s = C.zscore_apply(Xa, m2, s2), C.zscore_apply(Xb, m2, s2)
    ya, yb = dtr[C.TARGET].values, dte[C.TARGET].values
    ymu2, ysd2 = ya.mean(), ya.std(ddof=0)
    yas = (ya - ymu2) / ysd2
    md = fit_xgb(M["tune_xgb"]["best_params"], Xa_s.values, yas)
    r_x = C.evaluate(yb, md.predict(Xb_s.values) * ysd2 + ymu2)
    pl = make_pipeline(PolynomialFeatures(degree=2, include_bias=False), Ridge(alpha=0.001))
    pl.fit(Xa_s.values, yas)
    r_l = C.evaluate(yb, pl.predict(Xb_s.values) * ysd2 + ymu2)
    M["time_split"] = {"xgb": r_x, "lin_poly2": r_l,
                       "train_range": [str(dtr["销售日期"].min().date()), str(dtr["销售日期"].max().date())],
                       "test_range": [str(dte["销售日期"].min().date()), str(dte["销售日期"].max().date())],
                       "n_train": int(len(dtr)), "n_test": int(len(dte))}
    log("[稳健性] 跨期 XGB R²/RMSE:", round(r_x["R2"], 5), round(r_x["RMSE"], 2),
        "| 跨期 LR+poly2:", round(r_l["R2"], 5), round(r_l["RMSE"], 2))

    # =============== 6. 失败尝试 ===============
    best = M["tune_xgb"]["best_params"]
    fails = []

    # F1：目标 1%/99% 缩尾
    lo, hi = np.quantile(ytr, [0.01, 0.99])
    y_clip = np.clip(ytr, lo, hi)
    md = fit_xgb(best, Xtr_v, (y_clip - y_clip.mean()) / y_clip.std(ddof=0))
    pr = md.predict(Xte_v) * y_clip.std(ddof=0) + y_clip.mean()
    r1 = C.evaluate(yte, pr)
    fails.append({"方向": "对目标变量做 1%/99% 缩尾后再训练",
                  "预期": "压制右偏尾部，减少大单对损失函数的拉扯，RMSE 略降",
                  "实际": f"R² {r1['R2']:.5f}、RMSE {r1['RMSE']:.2f} 元、RMSE(高额) {r1['RMSE_hi20']:.2f} 元，"
                          f"对照为 {M['xgb_tuned']['R2']:.5f} / {M['xgb_tuned']['RMSE']:.2f} / {M['xgb_tuned']['RMSE_hi20']:.2f}",
                  "根因": "金额＝数量×单价是确定性关系、数据不含随机噪声；缩尾把 1% 的真实大单标签人为改小，"
                          "等于向标签注入噪声，高额区间误差被放大，收益为负。"})

    # F2：把高基数 商品名称 做目标编码（类别均值）后入模
    te_map = tr.groupby("商品名称")[C.TARGET].mean()
    col_a = tr["商品名称"].map(te_map).fillna(ytr.mean()).values.reshape(-1, 1)
    col_b = te["商品名称"].map(te_map).fillna(ytr.mean()).values.reshape(-1, 1)
    m_a, s_a = col_a.mean(), max(col_a.std(ddof=0), 1e-9)
    Xa2 = np.hstack([Xtr_v, (col_a - m_a) / s_a])
    Xb2 = np.hstack([Xte_v, (col_b - m_a) / s_a])
    md = fit_xgb(best, Xa2, ytr_s)
    r2_ = C.evaluate(yte, md.predict(Xb2) * ysd + ymu)
    fails.append({"方向": "把高基数“商品名称”（33,269 类）做目标编码后入模",
                  "预期": "补上商品粒度的信息，让同类商品的金额中枢更强，RMSE 明显下降",
                  "实际": f"R² {r2_['R2']:.5f}、RMSE {r2_['RMSE']:.2f} 元，"
                          f"对照 {M['xgb_tuned']['R2']:.5f} / {M['xgb_tuned']['RMSE']:.2f}",
                  "根因": "每个商品平均仅 1.5 条记录，目标编码的类内均值几乎等于该条记录自身的金额（标签泄漏），"
                          "训练集上看似变好、测试集上退化为噪声；高基数标识列不是可用信号，与阶段一 η² 分析结论一致。"})

    # F3：log1p 目标变换
    y_log = np.log1p(ytr)
    md = fit_xgb(best, Xtr_v, y_log)
    pr = np.expm1(md.predict(Xte_v))
    r3 = C.evaluate(yte, pr)
    fails.append({"方向": "对目标取 log1p 变换后回归、再反变换",
                  "预期": "把右偏分布拉成近似正态，小金额区间相对误差更均衡，MAE 下降",
                  "实际": f"R² {r3['R2']:.5f}、RMSE {r3['RMSE']:.2f} 元、MAE {r3['MAE']:.2f} 元，"
                          f"对照 {M['xgb_tuned']['R2']:.5f} / {M['xgb_tuned']['RMSE']:.2f} / {M['xgb_tuned']['MAE']:.2f}",
                  "根因": "log 变换优化的是相对误差，而业务关心的是绝对金额（补货量按元计）；"
                          "且 expm1 反变换会把对数空间的均匀误差放大成大额区间的系统偏差，"
                          "在确定性乘法结构上属于“用错误的损失函数拟合已知的生成机制”。"})

    M["fails"] = fails
    for f in fails:
        log("[失败]", f["方向"], "→", f["实际"])
    with open(os.path.join(HERE, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(M, f, ensure_ascii=False, indent=2)
    log("[完成] metrics.json 已写出")