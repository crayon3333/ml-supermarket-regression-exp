# -*- coding: utf-8 -*-
"""stage2/_check_baseline.py  复现阶段一基线，确认划分与特征口径一致。"""
import numpy as np
import common as C
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from xgboost import XGBRegressor

df = C.load_raw()
tr, te = C.make_split(df)
print("train/test:", len(tr), len(te))

Xtr, cmap = C.build_features(tr)
Xte, _ = C.build_features(te, cmap)
Xtr, Xte = C.align_columns(Xtr, Xte)
mu, sd = C.zscore_fit(Xtr)
Xtr_s, Xte_s = C.zscore_apply(Xtr, mu, sd), C.zscore_apply(Xte, mu, sd)

ytr, yte = tr[C.TARGET].values, te[C.TARGET].values
ymu, ysd = ytr.mean(), ytr.std(ddof=0)
ytr_s = (ytr - ymu) / ysd

print("features:", Xtr.shape[1], "| target mu/sd:", round(ymu, 2), round(ysd, 2))

m = LinearRegression().fit(Xtr_s.values, ytr_s)
p = m.predict(Xte_s.values) * ysd + ymu
print("LR  :", {k: round(v, 5) for k, v in C.evaluate(yte, p).items()},
      "| train R2", round(r2_score(ytr_s, m.predict(Xtr_s.values)), 5))

m2 = XGBRegressor(n_estimators=100, learning_rate=0.3, max_depth=6, n_jobs=2,
                  tree_method="hist", random_state=C.SEED)
m2.fit(Xtr_s.values, ytr_s)
p2 = m2.predict(Xte_s.values) * ysd + ymu
print("XGB :", {k: round(v, 5) for k, v in C.evaluate(yte, p2).items()},
      "| train R2", round(r2_score(ytr_s, m2.predict(Xtr_s.values)), 5))