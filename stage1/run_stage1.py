importpandasaspd
importnumpyasnp
从 sklearn.model_selection 导入 train_test_split
从 sklearn.preprocessing 导入标准正态Scaler
从 sklearn.linear_model 导入线性回归
从 sklearn.neighbors 导入KNeighborsRegressor
from sklearn.tree importDecisionTreeRegressor
from sklearn.svm importSVR
from sklearn.ensemble importRandomForestRegressor
导入XGBoost作为XGB
从 sklearn.metrics importr2_score, mean_squared_error
importtime

# 读取数据
df = pd.read_csv(清洗后的数据文件)
df = df.删除(销售金额轴1)
df[销售金额]

划分 8:2，seed=42
X_train, X_test, y_train, y_test =train_test_split(X, y, test_size=0.2, random_state=42)

# 标准化（SVR 需要）
scaler_x =StandardScaler()
scaler_y =标准Scaler()
X_train_scaled = scaler_x.fit_transform(X_train)
X_test_scaled = scaler_x.transform(X_test)
y_train_scaled = scaler_y.fit_transform(y_train.值.重塑(-1,1)).拉直()
y_test_scaled = scaler_y.变换(y_test.值.重塑(-1,1)).拉普拉斯展开()

模型 ={
    线性回归: 线性回归(),
    "KNN": K 近邻回归(),
    决策树: 决策树回归(random_state=42),
    "SVR(RBF)": SVR(kernel="rbf"),
    随机森林: RandomForestRegressor(random_state=42),
    "XGBoost"xgb.XGBRegressor(random_state=42)
}

result_list =[]
for名称，型号在 models.项目():
t0 = 时间。时间()
    如果姓名等于"SVR(RBF)":
        model.适合(X_train_scaled, y_train_scaled)
模型输出缩放后的预测值。预测(X_test_scaled)
缩放后的预测值inverse_transform(y_pred_scaled.reshape(-1,1)).展平()
    else:
        model.fit(X_train, y_train)
y_pred = model.predict(X_test)
t1 = 时间。时间()
t_pred0 = 时间。时间()
_ = 模型。预测(X_test_scaled 如果 name=="SVR(RBF)" 否则 X_test)
t_pred1 = time.time()
r2 =r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    result_list.append({
        算法名称
        R²: 四舍五入(r2,5),
        均方根误差（元）: round(rmse,2),
        训练(s): round(t1-t0,3),
        推理(s): round(t_pred1-t_pred0,4)
    })
res_df = pd.DataFrame(result_list)
print(res_df)
res_df.to_csv("stage1/model_result.csv", index=False编码为"utf-8-sig")
