from pandas import read_excel, DataFrame
import numpy as np
from matplotlib import pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
import os

# 设置中文字体
plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# 创建保存图表的目录
if not os.path.exists("bmi_clustering_results"):
    os.makedirs("bmi_clustering_results")

# 读取数据
data = read_excel("./data/附件.xlsx", sheet_name="男胎检测数据")

# 按孕妇代码分组
data_grouped = data.groupby("孕妇代码")


# 定义函数将检测孕周转换为天数
def weeks_to_weeks(week_str):
    parts = week_str.split("w")
    days = int(parts[0]) * 7
    if len(parts) > 1 and parts[1]:
        days += int(parts[1])
    return days / 7


# 定义函数来获取每个孕妇的个体预测结果
def individual_prediction(group):
    # 提取该孕妇的所有检测数据
    pregnant_id = group["孕妇代码"].iloc[0]
    bmi = group["孕妇BMI"].iloc[0]  # 假设每个孕妇的BMI是固定的

    # 转换检测孕周为周数
    group["检测孕周"] = group["检测孕周"].apply(weeks_to_weeks)
    group = group.sort_values("检测孕周")

    # 准备数据用于拟合
    X = group["检测孕周"].values.reshape(-1, 1)
    y = group["Y染色体浓度"].values

    # 使用多项式回归拟合该孕妇的数据
    poly = PolynomialFeatures(degree=2, include_bias=True)
    X_poly = poly.fit_transform(X)
    model = LinearRegression()
    model.fit(X_poly, y)

    # 预测并找到最早超过0.04的时间
    # 生成更密集的时间点进行预测
    days_range = np.linspace(X.min(), X.max() + 30, 1000).reshape(-1, 1)  # 额外预测30天
    days_range_poly = poly.transform(days_range)
    y_pred = model.predict(days_range_poly)

    # 找到最早超过0.04的时间点
    crossing_points = days_range[y_pred > 0.04]
    if len(crossing_points) > 0:
        earliest_day = crossing_points.min()
    else:
        # 如果在预测范围内没有超过阈值，使用最大预测值对应的天数
        earliest_day = np.nan

    # 记录预测结果和模型参数
    result = {
        "孕妇代码": pregnant_id,
        "BMI": bmi,
        "预测达标时间": earliest_day,
        "系数": model.coef_,
        "截距": model.intercept_,
        "原始数据": group,
        "预测数据": (days_range, y_pred),
    }

    return result


# 为每个孕妇进行个体预测
individual_results = []
for name, group in data_grouped:
    result = individual_prediction(group)
    individual_results.append(result)

# 筛选出有有效预测结果的数据
valid_results = [r for r in individual_results if not np.isnan(r["预测达标时间"])]

# 创建数据框用于聚类分析
cluster_data = DataFrame(
    {
        "孕妇代码": [r["孕妇代码"] for r in valid_results],
        "BMI": [r["BMI"] for r in valid_results],
        "预测达标时间": [r["预测达标时间"] for r in valid_results],
    }
)

cluster_data.to_excel("bmi_clustering_results/聚类分析数据.xlsx", index=False)

# ======================================================
# 仅对BMI进行聚类分析
# ======================================================

# 准备BMI数据用于聚类
X_bmi = cluster_data["BMI"].values.reshape(-1, 1)

# 使用肘部法则确定最佳聚类数（针对BMI）
plt.figure(figsize=(10, 6))
inertias_bmi = []
for k in range(1, 11):
    kmeans_bmi = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans_bmi.fit(X_bmi)
    inertias_bmi.append(kmeans_bmi.inertia_)
plt.plot(range(1, 11), inertias_bmi, marker="o")
plt.xlabel("聚类数 (k)")
plt.ylabel("惯性 (Inertia)")
plt.title("针对BMI的肘部法则确定最佳聚类数")
plt.grid(True)
plt.savefig("bmi_clustering_results/BMI_肘部法则.png")
plt.close()

# 选择最佳聚类数并执行K-means聚类（针对BMI）
best_k_bmi = 3
kmeans_bmi = KMeans(n_clusters=best_k_bmi, random_state=42, n_init=10)
bmi_clusters = kmeans_bmi.fit_predict(X_bmi)

# 添加BMI聚类结果到数据框
cluster_data["BMI聚类"] = bmi_clusters

# 可视化BMI聚类结果（直方图形式）
plt.figure(figsize=(12, 8))
colors = ["r", "g", "b", "c", "m", "y", "k"]
for i in range(best_k_bmi):
    cluster_bmi_values = cluster_data[cluster_data["BMI聚类"] == i]["BMI"]
    # 使用不同的透明度来区分重叠部分
    plt.hist(
        cluster_bmi_values,
        bins=20,
        alpha=0.6,
        color=colors[i % len(colors)],
        label=f"BMI聚类 {i + 1}",
        edgecolor="black",
    )

    # 标记聚类中心
    cluster_center = kmeans_bmi.cluster_centers_[i][0]
    plt.axvline(
        x=cluster_center,
        color=colors[i % len(colors)],
        linestyle="--",
        label=f"聚类 {i + 1} 中心: {cluster_center:.2f}",
    )

plt.xlabel("BMI值")
plt.ylabel("频数")
plt.title(f"BMI聚类结果 (k={best_k_bmi})")
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig("bmi_clustering_results/BMI聚类直方图.png")
plt.close()

# 可视化BMI聚类结果与预测达标时间的关系
plt.figure(figsize=(12, 8))
for i in range(best_k_bmi):
    cluster_points = cluster_data[cluster_data["BMI聚类"] == i]
    plt.scatter(
        cluster_points["BMI"],
        cluster_points["预测达标时间"],
        c=colors[i % len(colors)],
        label=f"BMI聚类 {i + 1}",
        alpha=0.6,
    )

    # 标记聚类中心
    cluster_center = kmeans_bmi.cluster_centers_[i][0]
    plt.axvline(x=cluster_center, color=colors[i % len(colors)], linestyle="--")

    # 计算每一类的95%位线
    cluster_time_values = cluster_points["预测达标时间"]
    cluster_time_95 = np.percentile(cluster_time_values, 5)
    print(cluster_time_95)  # 打印95%位线值
    plt.axhline(y=float(cluster_time_95), color=colors[i % len(colors)], linestyle="--")

plt.xlabel("BMI值")
plt.ylabel("预测达标时间 (周)")
plt.title("BMI聚类与预测达标时间的关系")
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig("bmi_clustering_results/BMI聚类与预测时间关系.png")
plt.close()

# 为每个BMI聚类生成统计信息
bmi_cluster_stats = []
for i in range(best_k_bmi):
    cluster_points = cluster_data[cluster_data["BMI聚类"] == i]
    bmi_mean = cluster_points["BMI"].mean()
    bmi_std = cluster_points["BMI"].std()
    bmi_min = cluster_points["BMI"].min()
    bmi_max = cluster_points["BMI"].max()
    time_mean = cluster_points["预测达标时间"].mean()
    time_std = cluster_points["预测达标时间"].std()
    count = len(cluster_points)

    bmi_cluster_stats.append(
        {
            "BMI聚类": i + 1,
            "平均BMI": bmi_mean,
            "BMI标准差": bmi_std,
            "BMI最小值": bmi_min,
            "BMI最大值": bmi_max,
            "平均预测时间": time_mean,
            "预测时间标准差": time_std,
            "样本数": count,
            "聚类中心BMI": kmeans_bmi.cluster_centers_[i][0],
        }
    )

# 创建BMI聚类统计信息表格并可视化
bmi_stats_df = DataFrame(bmi_cluster_stats)

plt.figure(figsize=(12, 8))
plt.axis("tight")
plt.axis("off")
# 准备表格数据
columns = ["BMI聚类", "平均BMI", "BMI最小值", "BMI最大值", "平均预测时间", "样本数"]
cell_text = []
for _, row in bmi_stats_df.iterrows():
    cell_text.append(
        [
            row["BMI聚类"],
            f"{row['平均BMI']:.2f}",
            f"{row['BMI最小值']:.2f}",
            f"{row['BMI最大值']:.2f}",
            f"{row['平均预测时间']:.2f}",
            row["样本数"],
        ]
    )
table = plt.table(cellText=cell_text, colLabels=columns, cellLoc="center", loc="center")
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1.2, 1.2)
plt.title("BMI聚类统计信息")
plt.savefig("bmi_clustering_results/BMI聚类统计信息.png")
plt.close()

# 按BMI聚类为每组生成预测图表
# 首先按BMI聚类分组
for cluster_id in range(best_k_bmi):
    # 获取该聚类的所有孕妇
    cluster_pregnants = cluster_data[cluster_data["BMI聚类"] == cluster_id][
        "孕妇代码"
    ].tolist()

    # 从valid_results中找到对应的孕妇数据
    cluster_results = [r for r in valid_results if r["孕妇代码"] in cluster_pregnants]

    # 为每个聚类创建一个综合图表
    plt.figure(figsize=(12, 8))

    # 为该聚类中的每个孕妇绘制预测曲线（使用透明色以显示整体趋势）
    for result in cluster_results:
        days_range, y_pred = result["预测数据"]
        plt.plot(days_range, y_pred, alpha=0.2, color=colors[cluster_id % len(colors)])

    # 绘制阈值线
    plt.axhline(y=0.04, color="g", linestyle="--", label="达标阈值 (0.04)")

    plt.xlabel("检测天数")
    plt.ylabel("Y染色体浓度")
    plt.title(
        f"BMI聚类 {cluster_id + 1} 的预测曲线分布\n"
        f"BMI范围: {bmi_stats_df.loc[cluster_id, 'BMI最小值']:.2f} - {bmi_stats_df.loc[cluster_id, 'BMI最大值']:.2f}, "
        f"样本数: {bmi_stats_df.loc[cluster_id, '样本数']}"
    )
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"bmi_clustering_results/BMI聚类_{cluster_id + 1}_预测曲线分布.png")
    plt.close()

# 输出BMI聚类结果详情
print("\nBMI聚类统计信息：")
print(
    bmi_stats_df[
        ["BMI聚类", "平均BMI", "BMI最小值", "BMI最大值", "平均预测时间", "样本数"]
    ].to_string(index=False)
)

print("\n每个BMI聚类中心的详细信息：")
for i in range(best_k_bmi):
    print(f"BMI聚类 {i + 1}:")
    print(
        f"  BMI范围: {bmi_stats_df.loc[i, 'BMI最小值']:.2f} - {bmi_stats_df.loc[i, 'BMI最大值']:.2f}"
    )
    print(f"  聚类中心BMI: {bmi_stats_df.loc[i, '聚类中心BMI']:.2f}")
    print(f"  平均预测达标时间: {bmi_stats_df.loc[i, '平均预测时间']:.2f}天")
    print(f"  样本数: {bmi_stats_df.loc[i, '样本数']}")

# ======================================================
# 按聚类分组拟合数据
# ======================================================

print("\n开始按聚类分组拟合数据...")

# 准备每个聚类的拟合数据
cluster_fit_results = []

for cluster_id in range(best_k_bmi):
    # 获取该聚类的所有孕妇
    cluster_pregnants = cluster_data[cluster_data["BMI聚类"] == cluster_id][
        "孕妇代码"
    ].tolist()

    # 收集该聚类中所有孕妇的原始数据点
    all_days = []
    all_y_values = []

    for result in valid_results:
        if result["孕妇代码"] in cluster_pregnants:
            group = result["原始数据"]
            all_days.extend(group["检测孕周"].values)
            all_y_values.extend(group["Y染色体浓度"].values)

    # 转换为numpy数组并准备拟合
    X_cluster = np.array(all_days).reshape(-1, 1)
    y_cluster = np.array(all_y_values)

    # 对该聚类的数据进行多项式拟合
    poly_cluster = PolynomialFeatures(degree=2, include_bias=False)
    X_cluster_poly = poly_cluster.fit_transform(X_cluster)
    model_cluster = LinearRegression()
    model_cluster.fit(X_cluster_poly, y_cluster)

    # 生成预测数据用于绘图（扩大预测范围到额外90天）
    days_range_cluster = np.linspace(min(all_days), max(all_days) + 90, 1000).reshape(
        -1, 1
    )
    days_range_cluster_poly = poly_cluster.transform(days_range_cluster)
    y_pred_cluster = model_cluster.predict(days_range_cluster_poly)

    # 找到该聚类拟合曲线最早超过0.04的时间
    crossing_points_cluster = days_range_cluster[y_pred_cluster > 0.04]
    if len(crossing_points_cluster) > 0:
        earliest_day_cluster = crossing_points_cluster.min()
    else:
        earliest_day_cluster = np.nan

    # 计算95%以上预测值大于0.04的最早天数
    # 将预测数据点按天数排序
    sorted_indices = np.argsort(days_range_cluster.flatten())
    sorted_days = days_range_cluster[sorted_indices].flatten()
    sorted_predictions = y_pred_cluster[sorted_indices]

    # 计算每天累计合格率，
    daily_pass_rate = []
    for day in sorted_days:
        daily_pass_rate.append(np.mean(sorted_predictions[sorted_days <= day] > 0.04))

    # 计算累计合格率超过95%的最早天数
    # 正确计算累积平均值：前n天的平均值
    cumulative_pass_rate = np.cumsum(daily_pass_rate) / np.arange(
        1, len(daily_pass_rate) + 1
    )
    # 找到累计合格率超过95%的最早天数
    if np.any(cumulative_pass_rate >= 0.95):
        earliest_day_95_percent = sorted_days[np.argmax(cumulative_pass_rate >= 0.95)]
    else:
        earliest_day_95_percent = np.nan

    # 保存拟合结果
    cluster_fit_results.append(
        {
            "聚类ID": cluster_id + 1,
            "系数": model_cluster.coef_,
            "截距": model_cluster.intercept_,
            "预测达标时间": earliest_day_cluster,
            "95%以上数据大于0.04的最早天数": earliest_day_95_percent,
            "拟合数据": (days_range_cluster, y_pred_cluster),
            "原始数据点": (X_cluster, y_cluster),
        }
    )

    # 可视化聚类拟合结果
    plt.figure(figsize=(12, 8))

    # 绘制原始数据点
    plt.scatter(
        X_cluster,
        y_cluster,
        alpha=0.5,
        color=colors[cluster_id % len(colors)],
        label=f"聚类 {cluster_id + 1} 的原始数据点",
    )

    # 绘制拟合曲线
    plt.plot(
        days_range_cluster,
        y_pred_cluster,
        color=colors[cluster_id % len(colors)],
        linewidth=2,
        label=f"聚类 {cluster_id + 1} 的拟合曲线",
    )

    # 绘制阈值线
    plt.axhline(y=0.04, color="g", linestyle="--", label="达标阈值 (0.04)")

    # 如果找到达标时间，标记该时间点
    if not np.isnan(earliest_day_cluster):
        plt.axvline(
            x=earliest_day_cluster,
            color="r",
            linestyle="-",
            label=f"聚类预测达标时间: {earliest_day_cluster:.2f}天",
        )

    plt.xlabel("检测天数")
    plt.ylabel("Y染色体浓度")
    plt.title(
        f"BMI聚类 {cluster_id + 1} 的数据拟合结果\n"
        + f"拟合方程: y = {model_cluster.coef_[0]:.6f}x + {model_cluster.coef_[1]:.6f}x² + {model_cluster.intercept_:.6f}"
    )
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"bmi_clustering_results/BMI聚类_{cluster_id + 1}_拟合结果.png")
    plt.close()

# 输出聚类拟合结果
print("\n聚类拟合结果：")
for result in cluster_fit_results:
    print(f"聚类 {result['聚类ID']}:")
    print(
        f"  拟合方程: y = {result['系数'][0]:.6f}x + {result['系数'][1]:.6f}x² + {result['截距']:.6f}"
    )
    if not np.isnan(result["预测达标时间"]):
        print(f"  聚类整体预测达标时间(>0.04): {result['预测达标时间']:.2f}天")
    else:
        print("  在预测范围内未达到0.04阈值")

    if not np.isnan(result["95%以上数据大于0.04的最早天数"]):
        print(
            f"  95%以上数据大于0.04的最早天数: {result['95%以上数据大于0.04的最早天数']:.2f}天"
        )
    else:
        print("  在预测范围内未能达到95%数据大于0.04")
    print()

# 保存BMI聚类结果到Excel
cluster_data.to_excel("bmi_clustering_results/BMI聚类结果.xlsx", index=False)
print("所有结果已保存到 'bmi_clustering_results' 文件夹")
