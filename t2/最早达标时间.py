from pandas import read_excel, DataFrame
from matplotlib import pyplot as plt
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.model_selection import train_test_split

plt.rcParams["font.sans-serif"] = ["SimHei"]
data = read_excel("./data/附件.xlsx", sheet_name="男胎检测数据")


# 按孕妇代码分组
data_grouped = data.groupby("孕妇代码")


# 定义函数来获取每个孕妇最早达标时间
def get_earliest_reach_time(group):
    # 筛选Y染色体浓度>0.04的记录
    qualified = group[group["Y染色体浓度"] > 0.04]
    if not qualified.empty:
        # 返回最早的检测日期
        days = int(qualified["检测孕周"].min().split("w")[0]) * 7
        if qualified["检测孕周"].min().split("w")[1]:
            days += int(qualified["检测孕周"].min().split("w")[1])
        return days

    else:
        return 0


# 应用函数并显示结果
earliest_reach_times = data_grouped.apply(get_earliest_reach_time)
average_BMI = data_grouped["孕妇BMI"].mean()
print("每个孕妇的平均BMI：")
print(average_BMI)
print("每个孕妇Y染色体浓度最早超过0.04的时间：")
print(earliest_reach_times)

# 整合数据
data = DataFrame({"平均BMI": average_BMI, "最早达标时间": earliest_reach_times})

# 清洗为零的数据
data = data.drop(data[data["最早达标时间"] == 0].index)

# 准备数据用于拟合预测
X = data["平均BMI"].values.reshape(-1, 1)
y = data["最早达标时间"].values

# 分割训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 创建多项式特征（使用2次多项式进行拟合）
poly = PolynomialFeatures(degree=2, include_bias=False)
X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)
X_all_poly = poly.transform(X)

# 训练多项式回归模型
model = LinearRegression()
model.fit(X_train_poly, y_train)

# 预测
y_pred_test = model.predict(X_test_poly)
y_pred_all = model.predict(X_all_poly)

# 评估模型性能
r2 = r2_score(y_test, y_pred_test)
mse = mean_squared_error(y_test, y_pred_test)
print(f"\n模型性能评估：")
print(f"R² 评分: {r2:.4f}")
print(f"均方误差 (MSE): {mse:.4f}")

# 添加预测值到数据框
data["预测达标时间"] = y_pred_all

# 创建一个大图用于显示所有图表
plt.figure(figsize=(18, 15))

# 1. 原始数据散点图与拟合曲线
plt.subplot(3, 2, 1)
plt.scatter(data["平均BMI"], data["最早达标时间"], alpha=0.6, label="实际数据")

# 绘制拟合曲线（按BMI排序以便曲线平滑）
sorted_indices = np.argsort(X_all_poly[:, 0])
plt.plot(
    X_all_poly[sorted_indices, 0],
    y_pred_all[sorted_indices],
    "r-",
    linewidth=2,
    label="预测曲线",
)

plt.xlabel("平均BMI")
plt.ylabel("最早达标时间")
plt.title("最早达标时间与平均BMI的关系及拟合曲线")
plt.legend()

# 2. 预测值与实际值对比图
plt.subplot(3, 2, 2)
plt.scatter(data["平均BMI"], data["最早达标时间"], alpha=0.5, label="实际数据")
plt.scatter(data["平均BMI"], data["预测达标时间"], alpha=0.5, label="预测数据")
plt.xlabel("平均BMI")
plt.ylabel("时间")
plt.title("预测值与实际值对比")
plt.legend()

# 3. 残差图（评估模型拟合效果）
plt.subplot(3, 2, 3)
residuals = data["最早达标时间"] - data["预测达标时间"]
plt.scatter(data["平均BMI"], residuals)
plt.axhline(y=0, color="r", linestyle="-", alpha=0.3)
plt.xlabel("平均BMI")
plt.ylabel("残差")
plt.title("残差图")

# 4. 数据分布直方图
plt.subplot(3, 2, 4)
plt.hist(data["平均BMI"], bins=20, alpha=0.7, label="BMI分布")
plt.xlabel("平均BMI")
plt.ylabel("频次")
plt.title("BMI分布直方图")
plt.legend()

# 使用预测值进行聚类分析
# 准备聚类数据（使用预测达标时间）
cluster_data = np.column_stack((data["平均BMI"].values, data["预测达标时间"].values))

# 使用肘部法则确定最佳聚类数
plt.subplot(3, 2, 5)
inertias = []
for k in range(1, 11):
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(cluster_data)
    inertias.append(kmeans.inertia_)
plt.plot(range(1, 11), inertias, marker="o")
plt.xlabel("聚类数 (k)")
plt.ylabel("惯性 (Inertia)")
plt.title("肘部法则确定最佳聚类数（使用预测值）")

# 选择最佳聚类数并执行K-means聚类
best_k = 3
kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
clusters = kmeans.fit_predict(cluster_data)

# 添加聚类结果到数据框
data["预测值聚类"] = clusters

# 可视化聚类结果（使用预测值）
plt.subplot(3, 2, 6)
colors = ["r", "g", "b", "c", "m", "y", "k"]
for i in range(best_k):
    cluster_data_points = data[data["预测值聚类"] == i]
    plt.scatter(
        cluster_data_points["平均BMI"],
        cluster_data_points["预测达标时间"],
        c=colors[i % len(colors)],
        label=f"聚类 {i + 1}",
    )
plt.scatter(
    kmeans.cluster_centers_[:, 0],
    kmeans.cluster_centers_[:, 1],
    s=200,
    c="black",
    marker="X",
    label="聚类中心",
)
plt.xlabel("平均BMI")
plt.ylabel("预测达标时间")
plt.title(f"基于预测达标时间的BMI聚类结果 (k={best_k})")
plt.legend()

plt.tight_layout()
plt.show()

# 创建新的图表来详细展示聚类结果
plt.figure(figsize=(15, 10))

# 1. 聚类结果的详细可视化
plt.subplot(2, 1, 1)
for i in range(best_k):
    cluster_data_points = data[data["预测值聚类"] == i]
    plt.scatter(
        cluster_data_points["平均BMI"],
        cluster_data_points["预测达标时间"],
        c=colors[i % len(colors)],
        label=f"聚类 {i + 1}",
    )
plt.scatter(
    kmeans.cluster_centers_[:, 0],
    kmeans.cluster_centers_[:, 1],
    s=200,
    c="black",
    marker="X",
    label="聚类中心",
)
plt.xlabel("平均BMI")
plt.ylabel("预测达标时间")
plt.title(f"基于预测达标时间的BMI聚类结果 (k={best_k})")
plt.legend()

# 2. 显示每个聚类的统计信息
plt.subplot(2, 1, 2)
cluster_stats = []
for i in range(best_k):
    cluster_data_points = data[data["预测值聚类"] == i]
    bmi_mean = cluster_data_points["平均BMI"].mean()
    bmi_std = cluster_data_points["平均BMI"].std()
    bmi_min = cluster_data_points["平均BMI"].min()
    bmi_max = cluster_data_points["平均BMI"].max()
    time_mean = cluster_data_points["预测达标时间"].mean()
    time_std = cluster_data_points["预测达标时间"].std()
    count = len(cluster_data_points)
    cluster_stats.append(
        [
            f"聚类 {i + 1}",
            bmi_mean,
            bmi_std,
            bmi_min,
            bmi_max,
            time_mean,
            time_std,
            count,
        ]
    )

# 创建统计信息表格
stats_df = DataFrame(
    cluster_stats,
    columns=[
        "聚类",
        "平均BMI",
        "BMI标准差",
        "BMI最小值",
        "BMI最大值",
        "平均预测时间",
        "预测时间标准差",
        "样本数",
    ],
)

# 绘制表格
plt.axis("tight")
plt.axis("off")
table = plt.table(
    cellText=stats_df.values, colLabels=stats_df.columns, cellLoc="center", loc="center"
)
table.auto_set_font_size(False)
table.set_fontsize(10)
plt.title("基于预测达标时间的BMI聚类统计信息")

plt.tight_layout()
plt.show()

# 输出聚类结果详情
print("\n基于预测达标时间的BMI聚类统计信息：")
print(stats_df)

# 单独输出每个聚类中心的详细信息
print("\n每个聚类的详细信息：")
for i in range(best_k):
    cluster_data_points = data[data["预测值聚类"] == i]
    bmi_min = cluster_data_points["平均BMI"].min()
    bmi_max = cluster_data_points["平均BMI"].max()
    center_bmi = kmeans.cluster_centers_[i][0]
    center_time = kmeans.cluster_centers_[i][1]
    print(f"聚类 {i + 1}:")
    print(f"  BMI范围: {bmi_min:.2f} - {bmi_max:.2f}")
    print(f"  聚类中心: BMI={center_bmi:.2f}, 预测达标时间={center_time:.2f}")
    print(f"  样本数: {len(cluster_data_points)}")

# 输出模型参数，便于后续使用
print("\n预测模型参数：")
print(f"  系数: {model.coef_}")
print(f"  截距: {model.intercept_}")
print(
    f"  模型公式: y = {model.intercept_:.4f} + {model.coef_[0]:.4f}*x + {model.coef_[1]:.4f}*x²"
)
