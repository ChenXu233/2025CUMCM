from pandas import read_excel
from matplotlib import pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from scipy.optimize import curve_fit

import numpy as np

plt.rcParams["font.sans-serif"] = ["SimHei"]
data = read_excel("./data/附件.xlsx", sheet_name="男胎检测数据")

days = []
BMIs = []
y_concentrations = []
num = 0

for i in data.iloc:
    time = i["检测孕周"].split("w")
    day = int(time[0]) * 7
    if time[1]:
        day += int(time[1])

    # if i["Y染色体浓度"] < 0.04:
    #     continue

    if i["在参考基因组上比对的比例"] < 0.770:
        continue

    if i["重复读段的比例"] > 0.035:
        continue

    if i["被过滤掉读段数的比例"] > 0.027:
        continue

    days.append(day)
    BMIs.append(i["孕妇BMI"])
    y_concentrations.append(i["Y染色体浓度"])
    num += 1

print(f"共处理了{num}条数据")

days = np.array(days).reshape(-1, 1)
BMIs = np.array(BMIs)
y_concentrations = np.array(y_concentrations)


linear_model = LinearRegression()
linear_model.fit(days, y_concentrations)
linear_pred = linear_model.predict(days)


log_model_func = lambda x, a, b: a * np.log(x) + b
# 拟合数据获取参数（展平输入数据为一维数组）
params, _ = curve_fit(log_model_func, days.flatten(), y_concentrations.flatten())
# 计算预测值
log_pred = log_model_func(days.flatten(), *params)
# 计算R²分数
ss_res = np.sum((y_concentrations.flatten() - log_pred) ** 2)
ss_tot = np.sum((y_concentrations.flatten() - np.mean(y_concentrations.flatten())) ** 2)
r_squared = 1 - (ss_res / ss_tot)

# 多项式拟合
poly = PolynomialFeatures(degree=3, include_bias=False)
X_poly = poly.fit_transform(days)
poly_model = LinearRegression()
poly_model.fit(X_poly, y_concentrations)
poly_pred = poly_model.predict(X_poly)
poly_r_squared = poly_model.score(X_poly, y_concentrations)

plt.figure(figsize=(18, 5))
plt.subplot(1, 3, 1)
plt.scatter(days.flatten(), y_concentrations, c=BMIs, cmap="coolwarm")
plt.plot(
    days.flatten(),
    linear_pred,
    color="red",
    label=f"线性拟合 (R² = {linear_model.score(days, y_concentrations):.3f})",
)
plt.xlabel("孕周 (天)")
plt.ylabel("Y染色体浓度")
plt.title("天数与Y染色体浓度的线性拟合")
plt.legend()
plt.grid(True)


plt.subplot(1, 3, 2)
plt.scatter(days.flatten(), y_concentrations, c=BMIs, cmap="coolwarm")
plt.scatter(
    days.flatten(), log_pred, color="green", label=f"对数拟合 (R² = {r_squared:.3f})"
)
plt.xlabel("孕周 (天)")
plt.ylabel("Y染色体浓度")
plt.title("天数与Y染色体浓度的对数拟合")
plt.legend()
plt.grid(True)

plt.subplot(1, 3, 3)
plt.scatter(days.flatten(), y_concentrations, c=BMIs, cmap="coolwarm")
plt.scatter(
    days.flatten(),
    poly_pred,
    color="green",
    label=f"多项式拟合 (R² = {poly_r_squared:.3f})",
)
plt.xlabel("孕周 (天)")
plt.ylabel("Y染色体浓度")
plt.title("天数与Y染色体浓度的多项式拟合")
plt.legend()
plt.grid(True)
plt.show()
