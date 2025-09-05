from matplotlib.pylab import rand
import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import warnings

warnings.filterwarnings("ignore")
# 设置中文显示
plt.rcParams["font.sans-serif"] = ["SimHei", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False

# 全局设置
default_threshold = 0.04


# 预处理数据
def preprocess_data(file_path):
    """预处理数据"""
    # 读取数据
    data = pd.read_excel(file_path, sheet_name="男胎检测数据")

    # 1. 清洗重复数据
    data.drop_duplicates(inplace=True)
    print(f"去重后数据形状: {data.shape}")

    # 2. 清洗异常数据
    data = data[(data["Y染色体浓度"] > 0) & (data["Y染色体浓度"] < 1)]
    data = data[
        (data["在参考基因组上比对的比例"] > 0) & (data["在参考基因组上比对的比例"] < 1)
    ]
    data = data[(data["重复读段的比例"] < 1) & (data["重复读段的比例"] > 0)]
    data = data[(data["被过滤掉读段数的比例"] < 1) & (data["被过滤掉读段数的比例"] > 0)]
    data = data[(data["孕妇BMI"] < 40) & (data["孕妇BMI"] > 15)]

    # 3. 处理缺失数据
    for i in data.iloc:
        if not i["末次月经"]:
            time = i["检测孕周"].split("w")
            day = int(time[0]) * 7
            if time[1]:
                day += int(time[1])
            i["末次月经"] = (
                datetime.strptime(i["检测日期"], r"%Y/%m/%d") - timedelta(days=day)
            ).strftime(r"%Y/%m/%d")

    # 4. 转化孕周数据
    days = []
    for i in data["检测孕周"]:
        time = i.split("w")
        day = int(time[0]) * 7
        if time[1]:
            day += int(time[1])
        days.append(day)
    data["检测孕周"] = [i / 7 for i in days]

    # 5. 遵循3σ法制将GC含量异常值删除
    mean = data["GC含量"].mean()
    std = data["GC含量"].std()
    data = data[(data["GC含量"] >= mean - 3 * std) & (data["GC含量"] <= mean + 3 * std)]

    print("清洗后数据形状: ", data.shape)
    return data


# 训练多元回归模型
def train_multivariate_model(data):
    """从数据中训练多元回归模型"""

    X = data[["孕妇BMI", "检测孕周"]].values
    y = data["Y染色体浓度"].values

    # 创建多项式特征（3次多项式）
    poly = PolynomialFeatures(degree=3, include_bias=False)
    X_poly = poly.fit_transform(X)

    # 训练线性回归模型
    model = LinearRegression()
    model.fit(X_poly, y)

    # 输出模型系数，用于调试
    print("多元回归模型已训练完成")
    print(f"模型截距: {model.intercept_}")
    print(f"模型系数: {model.coef_}")

    return model, poly


# 计算最早达标时间的函数
def calculate_reach_time(group, threshold, model=None, poly=None):
    # 获取该孕妇的BMI
    bmi = group["孕妇BMI"].mean()

    # 筛选出达标的记录
    qualified = group[group["Y染色体浓度"] >= threshold]

    # 获取该孕妇的检测次数
    test_count = len(group)

    # 情况1：数据量大于等于3，且有达标记录
    if test_count >= 3 and not qualified.empty:
        # 使用多项式拟合找出最早达标时间
        X = group["检测孕周"].values.reshape(-1, 1)
        y = group["Y染色体浓度"].values

        # 使用2次多项式拟合
        poly_individual = PolynomialFeatures(degree=2)
        X_poly = poly_individual.fit_transform(X)

        model_individual = LinearRegression()
        model_individual.fit(X_poly, y)

        # 寻找最早达标时间（从最小孕周开始搜索）
        min_week = group["检测孕周"].min()
        max_week = group["检测孕周"].max()
        step = 0.1

        for week in np.arange(min_week, max_week + 10, step):
            week_poly = poly_individual.transform([[week]])
            predicted_y = model_individual.predict(week_poly)[0]
            if predicted_y >= threshold:
                return {"达标时间": week, "方法": "多项式拟合"}

        # 如果拟合曲线没有找到达标时间，回退到直接查找
        return {"达标时间": qualified["检测孕周"].min(), "方法": "直接查找"}

    # 情况2：数据量少于3，且有达标记录
    elif not qualified.empty:
        return {"达标时间": qualified["检测孕周"].min(), "方法": "直接查找"}

    # 情况3：没有达标记录，使用多元回归模型计算
    else:
        if model is None or poly is None:
            raise ValueError("多元回归模型未提供")

        # 搜索达标时间
        for week in np.arange(10, 30, 0.1):  # 从10周到30周，以周为单位
            week_value = week / 7  # 转换为周
            # 准备特征向量 [BMI, 孕周]
            features = np.array([[bmi, week_value]])
            # 转换为多项式特征
            features_poly = poly.transform(features)
            # 预测Y染色体浓度
            predicted_y = model.predict(features_poly)[0]

            if predicted_y >= threshold:
                return {"达标时间": week, "方法": "多元回归模型"}

        # 如果仍未找到，返回None
        return {"达标时间": None, "方法": "无达标时间"}


# 获取每个孕妇的最早达标时间
def get_individual_reach_time(processed_data, threshold=default_threshold):
    """计算每个孕妇的最早达标时间"""
    # 首先训练多元回归模型
    model, poly = train_multivariate_model(processed_data)

    # 按孕妇代码分组并计算
    results = processed_data.groupby("孕妇代码").apply(
        lambda group: calculate_reach_time(group, threshold, model, poly)
    )

    # 转换为DataFrame
    results_df = pd.DataFrame(list(results), index=results.index)

    # 添加平均BMI
    avg_bmi = processed_data.groupby("孕妇代码")["孕妇BMI"].mean()
    results_df["平均BMI"] = avg_bmi

    # 过滤掉没有达标时间的记录
    results_df = results_df.dropna(subset=["达标时间"])

    print(f"计算出达标时间的孕妇数量: {len(results_df)}")
    return results_df


# 对BMI进行分组
def group_by_bmi(individual_results):
    """对BMI进行分组"""
    # 创建结果副本
    bmi_groups = individual_results.copy()

    # 定义BMI分组边界
    def get_bmi_group(bmi):
        if 20 <= bmi < 28:
            return 0  # [20,28)
        elif 28 <= bmi < 32:
            return 1  # [28,32)
        elif 32 <= bmi < 36:
            return 2  # [32,36)
        elif 36 <= bmi < 40:
            return 3  # [36,40)
        else:
            return 4  # 40以上

    # 应用分组函数
    bmi_groups["BMI分组"] = bmi_groups["平均BMI"].apply(get_bmi_group)

    # 计算每个分组的统计信息
    group_stats = bmi_groups.groupby("BMI分组").agg(
        {
            "平均BMI": ["mean", "std", "min", "max"],
            "达标时间": ["mean", "std"],
            "方法": lambda x: x.value_counts().to_dict(),
        }
    )

    # 重命名列
    group_stats.columns = [
        "平均BMI",
        "BMI标准差",
        "BMI最小值",
        "BMI最大值",
        "平均达标时间",
        "达标时间标准差",
        "方法分布",
    ]

    # 添加分组标签
    group_labels = {0: "[20,28)", 1: "[28,32)", 2: "[32,36)", 3: "[36,40)", 4: "40以上"}
    group_stats.insert(0, "分组标签", [group_labels[i] for i in group_stats.index])

    print("BMI分组数量: 5")
    return bmi_groups, group_stats


# 可视化结果
def visualize_results(bmi_groups, group_stats):
    """可视化结果"""

    # 创建图表
    plt.figure(figsize=(15, 10))

    # 1. BMI与达标时间的散点图，按分组着色
    plt.subplot(2, 2, 1)
    colors = ["r", "g", "b", "c", "m", "y", "k"]

    # 获取有效的分组ID（确保索引存在）
    valid_group_ids = []
    for group_id in group_stats.index:
        if len(bmi_groups[bmi_groups["BMI分组"] == group_id]) > 0:
            valid_group_ids.append(group_id)

    for idx, group_id in enumerate(valid_group_ids):
        group_data = bmi_groups[bmi_groups["BMI分组"] == group_id]
        group_data.sort_values("达标时间")

        # 获取分组标签或使用默认标签
        group_label = group_stats.loc[group_id].get("分组标签", f"分组 {idx + 1}")

        plt.scatter(
            group_data["平均BMI"],
            group_data["达标时间"],
            c=colors[idx % len(colors)],
            alpha=0.6,
            label=group_label,
        )

        # 前95%位置数据达标区间
        h = group_data["达标时间"].quantile(0.05)
        print(f"{group_label} 95%位置达标时间: {h}")
        plt.axhline(
            y=h,
            color=colors[idx % len(colors)],
            linestyle="--",
            label=f"{group_label} 95%达标时间",
        )

        # 拟合每组的曲线
        X = np.array(group_data["平均BMI"]).reshape(-1, 1)
        y = np.array(group_data["达标时间"])
        if len(y) > 0 and y.any():
            model = LinearRegression()
            model.fit(X, y)

            # 预测
            x_pred = np.linspace(X.min(), X.max(), 100).reshape(-1, 1)
            y_pred = model.predict(x_pred)

            plt.plot(x_pred, y_pred, colors[idx % len(colors)] + "-", alpha=0.8)

    plt.xlabel("BMI")
    plt.ylabel("达标时间（周）")
    plt.title("BMI分组与最早达标时间的关系")
    plt.legend()

    # 2. BMI分布图
    plt.subplot(2, 2, 2)
    for idx, group_id in enumerate(valid_group_ids):
        group_data = bmi_groups[bmi_groups["BMI分组"] == group_id]
        group_label = group_stats.loc[group_id].get("分组标签", f"分组 {idx + 1}")
        plt.hist(group_data["平均BMI"], bins=15, alpha=0.5, label=group_label)

    plt.xlabel("BMI")
    plt.ylabel("频率")
    plt.title("BMI分布")
    plt.legend()

    # 3. 达标时间分布图
    plt.subplot(2, 2, 3)
    for idx, group_id in enumerate(valid_group_ids):
        group_data = bmi_groups[bmi_groups["BMI分组"] == group_id]
        group_label = group_stats.loc[group_id].get("分组标签", f"分组 {idx + 1}")
        plt.hist(group_data["达标时间"], bins=15, alpha=0.5, label=group_label)

    plt.xlabel("达标时间（天）")
    plt.ylabel("频率")
    plt.title("达标时间分布")
    plt.legend()

    # 4. 分组统计信息表格
    plt.subplot(2, 2, 4)
    plt.axis("tight")
    plt.axis("off")

    # 准备表格数据
    table_data = []
    for idx, group_id in enumerate(valid_group_ids):
        try:
            stats = group_stats.loc[group_id]
            group_label = stats.get("分组标签", f"分组 {idx + 1}")

            # 确保访问的列存在
            avg_bmi = stats.get("平均BMI", 0)
            bmi_std = stats.get("BMI标准差", 0)
            bmi_min = stats.get("BMI最小值", 0)
            bmi_max = stats.get("BMI最大值", 0)
            avg_time = stats.get("平均达标时间", 0)
            time_std = stats.get("达标时间标准差", 0)

            row = [
                group_label,
                f"{avg_bmi:.2f} ± {bmi_std:.2f}",
                f"{bmi_min:.2f} - {bmi_max:.2f}",
                f"{avg_time:.2f} ± {time_std:.2f}",
            ]
            table_data.append(row)
        except Exception as e:
            print(f"处理分组 {group_id} 时出错: {e}")
            continue

    # 创建表格
    if table_data:
        table = plt.table(
            cellText=table_data,
            colLabels=["分组", "平均BMI", "BMI范围", "平均达标时间"],
            cellLoc="center",
            loc="center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        plt.title("BMI分组统计信息")

    plt.tight_layout()
    plt.savefig("bmi_group_analysis.png", dpi=300, bbox_inches="tight")
    plt.show()


# 保存结果到Excel文件
def save_results(
    processed_data, bmi_groups, group_stats, output_file="bmi_group_results.xlsx"
):
    """保存结果到Excel文件"""
    if bmi_groups is None or group_stats is None:
        print("请先获取分组结果")
        return

    with pd.ExcelWriter(output_file) as writer:
        # 保存原始数据
        processed_data.to_excel(writer, sheet_name="原始数据", index=False)

        # 保存每个孕妇的结果
        bmi_groups.to_excel(writer, sheet_name="孕妇达标时间", index=True)

        # 保存分组统计信息
        group_stats.to_excel(writer, sheet_name="BMI分组统计")

    print(f"结果已保存到 {output_file}")


def loss(b, individual_results, threshold=default_threshold):
    """损失函数：计算每个分割区间内的孕妇Y染色体满足条件的前5%分位数加权和

    参数:
    b: BMI分割点列表，如 [28, 32, 36]
    individual_results: 包含每个孕妇平均BMI和达标时间的数据框
    threshold: Y染色体浓度阈值，默认为0.04

    返回:
    加权损失值
    """
    # 确保分割点按升序排列
    b = sorted(b)

    # 根据分割点将BMI分组
    def get_bmi_group(bmi_value):
        for i, point in enumerate(b):
            if bmi_value < point:
                return i
        return len(b)

    # 应用分组
    grouped_results = individual_results.copy()
    grouped_results["BMI分组"] = grouped_results["平均BMI"].apply(get_bmi_group)

    # 计算总人数
    total_count = len(grouped_results)

    lengthes = []

    for i in range(len(b)):
        if i == 0:
            lengthes.append(b[i] - 20)
        else:
            lengthes.append(b[i] - b[i - 1])

    # 长度方差
    R = np.var(lengthes)

    # 计算每个分组的前5%分位数和权重
    loss_value = 0

    for group_id in range(len(b) + 1):
        # 获取该分组的数据
        group_data = grouped_results[grouped_results["BMI分组"] == group_id]
        if len(group_data) == 0:
            continue

        # 计算该分组的前5%分位数
        quantile_5 = group_data["达标时间"].quantile(0.05)

        # 计算权重（该分组人数占总人数的比例）
        weight = len(group_data) / total_count

        # 累加加权损失
        loss_value += quantile_5 * weight

    return loss_value + R * 75


# 模拟退火算法优化BMI分割点
def simulated_annealing(
    individual_results,
    n=3,
    search_range=(20, 40),
    initial_temp=600.0,
    cooling_rate=0.95,
    max_iterations=1000,
    min_temp=0.1,
):
    """使用模拟退火算法优化BMI分割点

    参数:
    individual_results: 包含每个孕妇平均BMI和达标时间的数据框
    n: 分割点数量，默认为3
    search_range: 搜索范围，默认为(20, 40)
    initial_temp: 初始温度，默认为100.0
    cooling_rate: 冷却率，默认为0.95
    max_iterations: 最大迭代次数，默认为1000
    min_temp: 最小温度，默认为0.1

    返回:
    最优分割点列表和最优损失值
    """
    import math
    import random

    # random.seed(45)
    # 获取BMI范围
    min_bmi, max_bmi = search_range

    # 生成初始解（对数分割点）
    current_solution = [
        min_bmi + (max_bmi - min_bmi) / (n + 1) * (i + 1) for i in range(n)
    ]

    current_loss = loss(current_solution, individual_results)

    # 记录最优解
    best_solution = current_solution.copy()
    best_loss = current_loss

    # 当前温度
    temp = initial_temp

    # 迭代计数器
    iteration = 0

    # 模拟退火过程
    while temp > min_temp and iteration < max_iterations:
        # 生成新解（随机调整一个分割点）
        new_solution = current_solution.copy()
        index = random.randint(0, n - 1)

        # 随机调整分割点，调整幅度与温度成正比
        adjustment = (random.random() - 0.5) * temp * 0.1
        new_solution[index] += adjustment

        # 确保分割点在有效范围内
        new_solution[index] = max(
            min_bmi + 0.1, min(new_solution[index], max_bmi - 0.1)
        )
        new_solution = sorted(new_solution)

        # 计算新解的损失值
        new_loss = loss(new_solution, individual_results)

        # 计算损失差值
        loss_diff = new_loss - current_loss

        # 决定是否接受新解
        if loss_diff < 0 or random.random() < math.exp(-loss_diff / temp):
            current_solution = new_solution.copy()
            current_loss = new_loss

            # 更新最优解
            if current_loss < best_loss:
                best_solution = current_solution.copy()
                best_loss = current_loss

        # 降低温度
        temp *= cooling_rate
        iteration += 1

        # 每1次迭代打印一次进度
        if iteration % 1 == 0:
            print(
                f"迭代 {iteration}, 温度: {temp:.2f}, 当前损失: {current_loss:.4f}, 最优损失: {best_loss:.4f}"
            )

    print(f"模拟退火优化完成，共迭代 {iteration} 次")
    return best_solution, best_loss


# 使用优化后的BMI分割点进行分组
def group_by_optimized_bmi(individual_results, optimized_b):
    """使用优化后的BMI分割点进行分组"""
    # 创建结果副本
    bmi_groups = individual_results.copy()

    # 根据优化后的分割点将BMI分组
    def get_bmi_group(bmi_value):
        for i, point in enumerate(optimized_b):
            if bmi_value < point:
                return i
        return len(optimized_b)

    # 应用分组函数
    bmi_groups["BMI分组"] = bmi_groups["平均BMI"].apply(get_bmi_group)

    # 计算每个分组的统计信息
    group_stats = bmi_groups.groupby("BMI分组").agg(
        {
            "平均BMI": ["mean", "std", "min", "max"],
            "达标时间": ["mean", "std", "quantile"],
            "方法": lambda x: x.value_counts().to_dict(),
        }
    )

    # 重命名列
    group_stats.columns = [
        "平均BMI",
        "BMI标准差",
        "BMI最小值",
        "BMI最大值",
        "平均达标时间",
        "达标时间标准差",
        "达标时间5%分位数",
        "方法分布",
    ]

    # 计算BMI范围
    group_stats["BMI范围"] = group_stats.apply(
        lambda row: f"{row['BMI最小值']:.2f} - {row['BMI最大值']:.2f}", axis=1
    )

    # 添加分组标签
    group_labels = {
        i: f"[{'<'.join([f'{b:.1f}' for b in sorted(optimized_b)[:i]])}{'<' if i < len(optimized_b) else '+'}"
        for i in range(len(optimized_b) + 1)
    }
    group_stats.insert(0, "分组标签", [group_labels[i] for i in group_stats.index])

    print(f"优化后的BMI分组数量: {len(group_stats)}")
    return bmi_groups, group_stats


# 主函数
def main(file_path="./data/附件.xlsx", threshold=default_threshold, n_split_points=3):
    # 执行分析流程
    print("=== 数据预处理阶段 ===")
    processed_data = preprocess_data(file_path)

    print("\n=== 计算个体达标时间 ===")
    individual_results = get_individual_reach_time(processed_data, threshold)

    print("\n=== 使用numpy优化算法优化BMI分割点 ===")
    optimized_b, best_loss = simulated_annealing(individual_results, n=n_split_points)
    print(f"优化后的BMI分割点: {[round(b, 2) for b in optimized_b]}")
    print(f"最优损失值: {best_loss:.4f}")

    print("\n=== 使用优化后的分割点进行分组分析 ===")
    optimized_bmi_groups, optimized_group_stats = group_by_optimized_bmi(
        individual_results, optimized_b
    )

    # 打印优化后的分组统计信息
    print("\n优化后的分组统计信息:")
    print(
        optimized_group_stats[
            ["分组标签", "平均BMI", "BMI范围", "平均达标时间", "达标时间5%分位数"]
        ]
    )

    # 计算原始分组的损失值进行比较
    print("\n=== 与原始固定分组方式比较 ===")
    original_b = [28, 32, 36]  # 原始分组的分割点
    original_loss_value = loss(original_b, individual_results)
    print(f"原始分组的损失值: {original_loss_value:.4f}")
    print(
        f"优化后损失值改善: {(original_loss_value - best_loss) / original_loss_value * 100:.2f}%"
    )

    # 可视化和保存结果
    print("\n=== 可视化和保存结果 ===")
    visualize_results(optimized_bmi_groups, optimized_group_stats)
    save_results(
        processed_data,
        optimized_bmi_groups,
        optimized_group_stats,
        "optimized_bmi_group_results.xlsx",
    )

    # 也保存原始分组结果用于比较
    print("\n=== 保存原始分组结果用于比较 ===")
    original_bmi_groups, original_group_stats = group_by_bmi(individual_results)
    save_results(
        processed_data,
        original_bmi_groups,
        original_group_stats,
        "original_bmi_group_results.xlsx",
    )


# 执行主函数
if __name__ == "__main__":
    main()
