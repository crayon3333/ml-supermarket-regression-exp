# -*- coding: utf-8 -*-
"""stage2/make_figs2.py  出图精修：fig3 坐标轴、fig5 标签留白、fig6 改成"元"为单位的瀑布式 Force Plot。"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import shap

import common as C
from xgboost import XGBRegressor

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figs")
M = json.load(open(os.path.join(HERE, "metrics.json"), encoding="utf-8"))

for fam in ["Microsoft YaHei", "SimHei"]:
    if any(f.name == fam for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.sans-serif"] = [fam]
        break
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 200
plt.rcParams["savefig.dpi"] = 200

# ---------- fig3：修 x 轴刻度 ----------
lc = M["scenB"]["learning_curve"]
sizes = lc["sizes"]
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 1.1]})
names = ["线性回归\n(原始 19 维)", "多项式交叉\ndegree=2", "仅加 1 列\n(数量×单价)", "Nystroem RBF\n+ Ridge"]
r2s = [M["lr_default"]["R2"], M["scenB"]["poly"]["R2"], M["scenB"]["cross_only"]["R2"], M["scenB"]["nystroem"]["R2"]]
rms = [M["lr_default"]["RMSE"], M["scenB"]["poly"]["RMSE"], M["scenB"]["cross_only"]["RMSE"], M["scenB"]["nystroem"]["RMSE"]]
xx = np.arange(4)
bars = ax[0].bar(xx, r2s, .55, color=["#b0b7c3", "#2e6da4", "#1f8a70", "#7d5ba6"])
for b, v, rm in zip(bars, r2s, rms):
    ax[0].text(b.get_x() + b.get_width() / 2, v + .002, f"{v:.4f}", ha="center", fontsize=8.6)
    ax[0].text(b.get_x() + b.get_width() / 2, v - .06, f"RMSE\n{rm:.1f} 元" if rm > 0.01 else "RMSE\n≈0",
               ha="center", fontsize=7.4, color="white")
ax[0].set_xticks(xx); ax[0].set_xticklabels(names, fontsize=8)
ax[0].set_ylim(0.86, 1.008); ax[0].set_ylabel("测试集 R²")
ax[0].set_title("(a) 线性模型补上交叉项前后的精度", fontsize=11); ax[0].grid(axis="y", alpha=.22)

for name, ys in [("线性回归(默认)", lc["线性回归(默认)"]),
                 ("线性回归+二阶多项式", lc["线性回归+二阶多项式"]),
                 ("XGBoost(调优后)", lc["XGBoost(调优后)"])]:
    ax[1].plot(sizes, np.maximum(ys, 1e-9), marker="o", ms=4.5, lw=1.8, label=name)
ax[1].set_xscale("log"); ax[1].set_yscale("log")
ax[1].set_xticks(sizes); ax[1].set_xticklabels(["2k", "5k", "10k", "20k", "40k"], fontsize=9)
ax[1].minorticks_off()
ax[1].set_xlabel("训练样本数"); ax[1].set_ylabel("测试集 RMSE / 元（对数刻度）")
ax[1].set_title("(b) 学习曲线：样本量对三类假设的影响", fontsize=11)
ax[1].legend(fontsize=8.4, frameon=False, loc="center left"); ax[1].grid(alpha=.25)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig3_scenB.png"), bbox_inches="tight"); plt.close(fig)
print("[fig3] 已重绘")

# ---------- 重新训练调优后 XGB，算 SHAP ----------
df = C.load_raw(); tr, te = C.make_split(df)
Xtr, cmap = C.build_features(tr); Xte, _ = C.build_features(te, cmap)
Xtr, Xte = C.align_columns(Xtr, Xte)
mu, sd = C.zscore_fit(Xtr)
Xtr_s, Xte_s = C.zscore_apply(Xtr, mu, sd), C.zscore_apply(Xte, mu, sd)
ytr, yte = tr[C.TARGET].values, te[C.TARGET].values
ymu, ysd = ytr.mean(), ytr.std(ddof=0)
FEATS = list(Xtr.columns)
best = M["tune_xgb"]["best_params"]
mdl = XGBRegressor(**best, n_jobs=2, tree_method="hist", random_state=C.SEED).fit(Xtr_s.values, (ytr - ymu) / ysd)
expl = shap.TreeExplainer(mdl)
sv = expl.shap_values(Xte_s.values) * ysd
pred = mdl.predict(Xte_s.values) * ysd + ymu

# ---------- fig5：全局 Top10，修正标签被裁切 ----------
mean_abs = np.abs(sv).mean(axis=0); order = np.argsort(mean_abs)[::-1]
top = order[:10][::-1]
fig, ax = plt.subplots(figsize=(8.2, 4.6))
ax.barh([FEATS[i] for i in top], [mean_abs[i] for i in top], color="#2e6da4", height=.62)
mx = mean_abs[top].max()
for y_, i in enumerate(top):
    v = mean_abs[i]
    ax.text(v + mx * .015, y_, f"{v:,.1f}" if v >= 1 else f"{v:.2f}", va="center", fontsize=8.3)
ax.set_xlim(0, mx * 1.18)
ax.set_xlabel("平均 |SHAP| / 元（该特征对单笔销售金额的平均绝对贡献）")
ax.set_title("场景 D：XGBoost 全局特征重要性 Top10（测试集 9,999 条）", fontsize=11)
ax.grid(axis="x", alpha=.25)
ax.annotate("前 2 位之后骤降 3 个数量级：\n其余 17 维合计平均贡献 < 0.6 元",
            xy=(mx * .58, 3.4), fontsize=8.5, color="#555")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig5_shap_global.png"), bbox_inches="tight"); plt.close(fig)
print("[fig5] 已重绘")

# ---------- fig6：以"元"为单位的瀑布式 Force Plot ----------
i_bad = int(M["scenD"]["hard_sample"]["index"])
contrib = sv[i_bad]
base = float(expl.expected_value) * ysd + ymu
items = [(FEATS[j], float(contrib[j]), float(Xte.iloc[i_bad][FEATS[j]])) for j in order]
head = [(n, v, r) for n, v, r in items if abs(v) > 5][:3]
rest = float(contrib.sum()) - sum(v for _, v, _ in head)
def lab_of(n, r):
    if n == "销售数量":
        return f"销售数量 = {r:.0f} 件"
    if n == "单价":
        return f"单价 = {r:.2f} 元"
    return n
labels = [lab_of(n, r) for n, v, r in head] + ["其余 17 维合计"]
vals = [v for _, v, _ in head] + [rest]

fig, ax = plt.subplots(figsize=(9.8, 3.1))
cur = base
for k, (lab, v) in enumerate(zip(labels, vals)):
    color = "#d9376e" if v > 0 else "#3f7fbf"
    ax.barh(k, v, left=cur, color=color, height=.55)
    ax.text(cur + v / 2, k, f"{v:+,.0f} 元" if abs(v) >= 5 else f"{v:+.1f} 元",
            ha="center", va="center", color="white" if abs(v) > 120 else "#333", fontsize=9)
    ax.plot([cur, cur], [k - .275, k + .275], color="#ffffff", lw=1.2)
    cur += v
ax.plot([cur, cur], [-.28, len(vals) - .5], color="#d9376e", lw=1.3, ls="-")
ax.axvline(base, color="#555", lw=1.2, ls="--")
ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=9.2)
ax.set_ylim(len(vals) - .45, -.75)
ax.set_xlim(base - .02 * (cur - base), cur + .30 * (cur - base))
ax.set_xlabel("销售金额 / 元")
ax.set_title("场景 D：困难样本 #6728 的 SHAP Force Plot（从基值逐项走到预测）", fontsize=10.5, pad=22)
ax.grid(axis="x", alpha=.2)
tr_ = ax.get_xaxis_transform()
ax.text(base, 1.012, f"模型基值 {base:,.0f} 元", transform=tr_, ha="center", va="bottom", fontsize=8.4, color="#555")
ax.text(cur + .015 * (cur - base), 1.4, f"预测 {cur:,.0f} 元\n真实 {yte[i_bad]:,.0f} 元\n低估 {abs(yte[i_bad]-cur):.0f} 元",
        ha="left", va="center", fontsize=8.6, color="#d9376e")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig6_force.png"), bbox_inches="tight"); plt.close(fig)
print("[fig6] 已重绘，base=%.1f pred=%.1f" % (base, cur))
json.dump({"base": base, "pred": float(cur), "head": head, "rest": rest},
          open(os.path.join(HERE, "force_meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
