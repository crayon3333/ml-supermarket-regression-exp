import pandas as pd

res = pd.read_csv("stage1/model_result.csv")
print("===== 可直接粘贴进报告表格 =====")
print(res.to_markdown(index=False))
