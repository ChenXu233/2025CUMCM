from pandas import read_excel, DataFrame
import numpy as np
from matplotlib import pyplot as plt
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
import os

# 设置中文字体
plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# 创建保存图表的目录
if not os.path.exists("bmi_group_results"):
    os.makedirs("bmi_group_results")

# 读取数据
data = read_excel("./data/附件.xlsx", sheet_name="男胎检测数据")

# 按孕妇代码分组，并筛选出数据项数不少于3的分组
data_grouped = (
    data.groupby("孕妇代码").filter(lambda x: len(x) >= 3).groupby("孕妇代码")
)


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

    times = len(X)
    # 使用多项式回归拟合该孕妇的数据
    poly = PolynomialFeatures(degree=3, include_bias=True)
    X_poly = poly.fit_transform(X)
    model = LinearRegression()
    model.fit(X_poly, y)

    # 预测并找到最早超过0.04的时间
    # 生成更密集的时间点进行预测
    days_range = np.linspace(X.min() - 4, X.max() + 4, 1000).reshape(-1, 1)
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
valid_results = [
    r for r in individual_results if not np.isnan(r["预测达标时间"]) and r["BMI"] < 40
]  # 排除BMI>=40的数据

# 创建数据框用于分组分析
group_data = DataFrame(
    {
        "孕妇代码": [r["孕妇代码"] for r in valid_results],
        "BMI": [r["BMI"] for r in valid_results],
        "预测达标时间": [r["预测达标时间"] for r in valid_results],
    }
)

group_data.to_excel("bmi_group_results/分组分析数据.xlsx", index=False)

# ======================================================
# 按固定BMI范围进行分组
# ======================================================


# 定义BMI分组函数
def get_bmi_group(bmi):
    if 20 <= bmi < 30:
        return 0  # 正常BMI组
    elif 30 <= bmi < 36:
        return 1  # 超重组
    elif 36 <= bmi < 40:
        return 2  # 肥胖组
    else:
        return -1  # 不在指定范围内


# 应用分组函数
group_data["BMI分组"] = group_data["BMI"].apply(get_bmi_group)

# 过滤掉不在指定范围内的数据
group_data = group_data[group_data["BMI分组"] != -1]

# 定义分组标签和颜色
group_labels = ["正常BMI (20-26)", "超重BMI (26-36)", "肥胖BMI (36-40)"]
colors = ["g", "y", "r"]  # 绿色表示正常，黄色表示超重，红色表示肥胖

best_k_bmi = 3  # 固定为3个分组

# 可视化BMI分组结果（直方图形式）
plt.figure(figsize=(12, 8))
for i in range(best_k_bmi):
    group_bmi_values = group_data[group_data["BMI分组"] == i]["BMI"]
    # 使用不同的透明度来区分重叠部分
    plt.hist(
        group_bmi_values,
        bins=20,
        alpha=0.6,
        color=colors[i % len(colors)],
        label=group_labels[i],
        edgecolor="black",
    )

    # 标记分组边界
    if i == 0:
        plt.axvline(x=20, color="k", linestyle="-")
        plt.axvline(x=26, color="k", linestyle="-")
    elif i == 1:
        plt.axvline(x=36, color="k", linestyle="-")
    elif i == 2:
        plt.axvline(x=40, color="k", linestyle="-")

plt.axvline(x=20, color="k", linestyle="-", label="分组边界 (20,26,36,40)")
plt.xlabel("BMI值")
plt.ylabel("频数")
plt.title("BMI分组结果")
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig("bmi_group_results/BMI分组直方图.png")
plt.close()

# 可视化BMI分组结果与预测达标时间的关系
plt.figure(figsize=(12, 8))
for i in range(best_k_bmi):
    group_points = group_data[group_data["BMI分组"] == i]
    plt.scatter(
        group_points["BMI"],
        group_points["预测达标时间"],
        c=colors[i % len(colors)],
        label=group_labels[i],
        alpha=0.6,
    )

    # 标记分组边界
    if i == 0:
        plt.axvline(x=20, color="k", linestyle="-")
        plt.axvline(x=26, color="k", linestyle="-")
    elif i == 1:
        plt.axvline(x=36, color="k", linestyle="-")
    elif i == 2:
        plt.axvline(x=40, color="k", linestyle="-")

    # 计算每一类的95%位线
    group_time_values = group_points["预测达标时间"]
    group_time_95 = np.percentile(group_time_values, 5)
    print(group_time_95)  # 打印95%位线值
    plt.axhline(y=float(group_time_95), color=colors[i % len(colors)], linestyle="--")

plt.axvline(x=20, color="k", linestyle="-", label="分组边界 (20,26,36,40)")
plt.xlabel("BMI值")
plt.ylabel("预测达标时间 (周)")
plt.title("BMI分组与预测达标时间的关系")
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig("bmi_group_results/BMI分组与预测时间关系.png")
plt.close()

# 为每个BMI分组生成统计信息
bmi_group_stats = []
for i in range(best_k_bmi):
    group_points = group_data[group_data["BMI分组"] == i]
    bmi_mean = group_points["BMI"].mean()
    bmi_std = group_points["BMI"].std()
    bmi_min = group_points["BMI"].min()
    bmi_max = group_points["BMI"].max()
    time_mean = group_points["预测达标时间"].mean()
    time_std = group_points["预测达标时间"].std()
    count = len(group_points)

    bmi_group_stats.append(
        {
            "BMI分组": i + 1,
            "平均BMI": bmi_mean,
            "BMI标准差": bmi_std,
            "BMI最小值": bmi_min,
            "BMI最大值": bmi_max,
            "平均预测时间": time_mean,
            "预测时间标准差": time_std,
            "样本数": count,
        }
    )

# 创建BMI分组统计信息表格并可视化
bmi_stats_df = DataFrame(bmi_group_stats)

plt.figure(figsize=(12, 8))
plt.axis("tight")
plt.axis("off")
# 准备表格数据
columns = ["BMI分组", "平均BMI", "BMI最小值", "BMI最大值", "平均预测时间", "样本数"]
cell_text = []
for _, row in bmi_stats_df.iterrows():
    cell_text.append(
        [
            row["BMI分组"],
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
plt.title("BMI分组统计信息")
plt.savefig("bmi_group_results/BMI分组统计信息.png")
plt.close()

# 按BMI分组为每组生成预测图表
# 首先按BMI分组分组
for group_id in range(best_k_bmi):
    # 获取该分组的所有孕妇
    group_pregnants = group_data[group_data["BMI分组"] == group_id]["孕妇代码"].tolist()

    # 从valid_results中找到对应的孕妇数据
    group_results = [r for r in valid_results if r["孕妇代码"] in group_pregnants]

    # 为每个分组创建一个综合图表
    plt.figure(figsize=(12, 8))

    # 为该分组中的每个孕妇绘制预测曲线（使用透明色以显示整体趋势）
    for result in group_results:
        days_range, y_pred = result["预测数据"]
        plt.plot(days_range, y_pred, alpha=0.2, color=colors[group_id % len(colors)])
        plt.scatter(
            result["原始数据"]["检测孕周"],
            result["原始数据"]["Y染色体浓度"],
            alpha=0.2,
            color=colors[group_id % len(colors)],
        )

    # 绘制阈值线
    plt.axhline(y=0.04, color="g", linestyle="--", label="达标阈值 (0.04)")

    plt.xlabel("检测周数")
    plt.ylabel("Y染色体浓度")
    plt.title(
        f"{group_labels[group_id]} 的预测曲线分布\n"
        f"BMI范围: {bmi_stats_df.loc[group_id, 'BMI最小值']:.2f} - {bmi_stats_df.loc[group_id, 'BMI最大值']:.2f}, "
        f"样本数: {bmi_stats_df.loc[group_id, '样本数']}"
    )
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"bmi_group_results/BMI分组_{group_id + 1}_预测曲线分布.png")
    plt.close()

# 输出BMI分组结果详情
print("\nBMI分组统计信息：")
print(
    bmi_stats_df[
        ["BMI分组", "平均BMI", "BMI最小值", "BMI最大值", "平均预测时间", "样本数"]
    ].to_string(index=False)
)

print("\n每个BMI分组的详细信息：")
for i in range(best_k_bmi):
    print(f"BMI分组 {i + 1} ({group_labels[i]}):")
    print(
        f"  BMI范围: {bmi_stats_df.loc[i, 'BMI最小值']:.2f} - {bmi_stats_df.loc[i, 'BMI最大值']:.2f}"
    )
    print(f"  平均预测达标时间: {bmi_stats_df.loc[i, '平均预测时间']:.2f}天")
    print(f"  样本数: {bmi_stats_df.loc[i, '样本数']}")

# ======================================================
# 按分组拟合数据
# ======================================================

print("\n开始按分组拟合数据...")

# 准备每个分组的拟合数据
group_fit_results = []

group_ids = range(best_k_bmi)
for group_id in group_ids:
    # 获取该分组的所有孕妇
    group_pregnants = group_data[group_data["BMI分组"] == group_id]["孕妇代码"].tolist()

    # 收集该分组中所有孕妇的原始数据点
    all_days = []
    all_y_values = []

    for result in valid_results:
        if result["孕妇代码"] in group_pregnants:
            group = result["原始数据"]
            all_days.extend(group["检测孕周"].values)
            all_y_values.extend(group["Y染色体浓度"].values)

    # 转换为numpy数组并准备拟合
    X_group = np.array(all_days).reshape(-1, 1)
    y_group = np.array(all_y_values)

    # 对该分组的数据进行多项式拟合
    poly_group = PolynomialFeatures(degree=2, include_bias=False)
    X_group_poly = poly_group.fit_transform(X_group)
    model_group = LinearRegression()
    model_group.fit(X_group_poly, y_group)

    # 生成预测数据用于绘图（扩大预测范围到额外90天）
    days_range_group = np.linspace(min(all_days), max(all_days), 1000).reshape(-1, 1)
    days_range_group_poly = poly_group.transform(days_range_group)
    y_pred_group = model_group.predict(days_range_group_poly)

    # 找到该分组拟合曲线最早超过0.04的时间
    crossing_points_group = days_range_group[y_pred_group > 0.04]
    if len(crossing_points_group) > 0:
        earliest_day_group = crossing_points_group.min()
    else:
        earliest_day_group = np.nan

    # 计算95%以上预测值大于0.04的最早天数
    # 将预测数据点按天数排序
    sorted_indices = np.argsort(days_range_group.flatten())
    sorted_days = days_range_group[sorted_indices].flatten()
    sorted_predictions = y_pred_group[sorted_indices]

    # 计算每天累计合格率
    daily_pass_rate = []
    for day in sorted_days:
        daily_pass_rate.append(np.mean(sorted_predictions[sorted_days <= day] > 0.04))

    # 计算累计合格率超过95%的最早周数
    # 正确计算累积平均值：前n天的平均值
    cumulative_pass_rate = np.cumsum(daily_pass_rate) / np.arange(
        1, len(daily_pass_rate) + 1
    )
    # 找到累计合格率超过95%的最早周数
    if np.any(cumulative_pass_rate >= 0.95):
        earliest_week_95_percent = sorted_days[np.argmax(cumulative_pass_rate >= 0.95)]
    else:
        earliest_week_95_percent = np.nan

    # 保存拟合结果
    group_fit_results.append(
        {
            "分组ID": group_id + 1,
            "系数": model_group.coef_,
            "截距": model_group.intercept_,
            "预测达标时间": earliest_day_group,
            "95%以上数据大于0.04的最早周数": earliest_week_95_percent,
            "拟合数据": (days_range_group, y_pred_group),
            "原始数据点": (X_group, y_group),
        }
    )

    # 可视化分组拟合结果
    plt.figure(figsize=(12, 8))

    # 绘制原始数据点
    plt.scatter(
        X_group,
        y_group,
        alpha=0.5,
        color=colors[group_id % len(colors)],
        label=f"{group_labels[group_id]} 的原始数据点",
    )

    # 绘制拟合曲线
    plt.plot(
        days_range_group,
        y_pred_group,
        color=colors[group_id % len(colors)],
        linewidth=2,
        label=f"{group_labels[group_id]} 的拟合曲线",
    )

    # 绘制阈值线
    plt.axhline(y=0.04, color="g", linestyle="--", label="达标阈值 (0.04)")

    # 如果找到达标时间，标记该时间点
    if not np.isnan(earliest_day_group):
        plt.axvline(
            x=earliest_day_group,
            color="r",
            linestyle="-",
            label=f"分组预测达标时间: {earliest_day_group:.2f}周",
        )

    plt.xlabel("检测周数")
    plt.ylabel("Y染色体浓度")
    plt.title(
        f"{group_labels[group_id]} 的数据拟合结果\n"
        + f"拟合方程: y = {model_group.coef_[0]:.6f}x + {model_group.coef_[1]:.6f}x² + {model_group.intercept_:.6f}"
    )
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"bmi_group_results/BMI分组_{group_id + 1}_拟合结果.png")
    plt.close()

# 输出分组拟合结果
print("\n分组拟合结果：")
for result in group_fit_results:
    group_id = result["分组ID"] - 1
    print(f"{group_labels[group_id]}:")
    print(
        f"  拟合方程: y = {result['系数'][0]:.6f}x + {result['系数'][1]:.6f}x² + {result['截距']:.6f}"
    )
    if not np.isnan(result["预测达标时间"]):
        print(f"  分组整体预测达标时间(>0.04): {result['预测达标时间']:.2f}天")
    else:
        print("  在预测范围内未达到0.04阈值")

    if not np.isnan(result["95%以上数据大于0.04的最早周数"]):
        print(
            f"  95%以上数据大于0.04的最早周数: {result['95%以上数据大于0.04的最早周数']:.2f}周"
        )
    else:
        print("  在预测范围内未能达到95%数据大于0.04")
    print()

# 保存BMI分组结果到Excel
group_data.to_excel("bmi_group_results/BMI分组结果.xlsx", index=False)
print("所有结果已保存到 'bmi_group_results' 文件夹")
