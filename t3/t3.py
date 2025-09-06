import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import warnings
from scipy.optimize import minimize
from scipy import stats

warnings.filterwarnings("ignore")
# 设置中文显示
plt.rcParams["font.sans-serif"] = ["SimHei", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False

# 全局设置
default_threshold = 0.04


# 预处理数据
def load_and_preprocess_data(file_path):
    """加载并预处理数据"""
    print("=== 加载并预处理数据 ===")
    # 读取数据
    raw_data = pd.read_excel(file_path, sheet_name="男胎检测数据")

    # 1. 清洗重复数据
    processed_data = raw_data.drop_duplicates().copy()
    print(f"去重后数据形状: {processed_data.shape}")

    # 2. 清洗异常数据
    processed_data = processed_data[
        (processed_data["Y染色体浓度"] > 0) & (processed_data["Y染色体浓度"] < 1)
    ]
    processed_data = processed_data[
        (processed_data["孕妇BMI"] < 40) & (processed_data["孕妇BMI"] > 15)
    ]
    processed_data = processed_data[
        (processed_data["年龄"] > 0) & (processed_data["年龄"] < 60)
    ]

    # 3. 处理缺失数据
    for i in processed_data.index:
        if pd.isna(processed_data.loc[i, "末次月经"]):
            time = str(processed_data.loc[i, "检测孕周"]).split("w")
            day = int(time[0]) * 7
            if len(time) > 1 and time[1]:
                day += int(time[1])
            # 假设检测日期格式正确
            detection_date = datetime.strptime(
                str(processed_data.loc[i, "检测日期"]), "%Y%m%d"
            )
            last_period = detection_date - timedelta(days=day)
            processed_data.loc[i, "末次月经"] = last_period.strftime("%Y/%m/%d")

    # 4. 转化孕周数据
    def convert_gestational_week(week_str):
        time = str(week_str).split("w")
        day = int(time[0]) * 7
        if len(time) > 1 and time[1]:
            day += int(time[1])
        return day / 7  # 转换为周

    processed_data["检测孕周"] = processed_data["检测孕周"].apply(
        convert_gestational_week
    )

    # 5. 采用箱线图法（IQR准则）将GC含量异常值删除
    q1 = processed_data["GC含量"].quantile(0.25)  # 计算下四分位数
    q3 = processed_data["GC含量"].quantile(0.75)  # 计算上四分位数
    iqr = q3 - q1  # 计算四分位距
    lower_bound = q1 - 1.5 * iqr  # 计算下限（Q1 - 1.5IQR）
    upper_bound = q3 + 1.5 * iqr  # 计算上限（Q3 + 1.5IQR）
    processed_data = processed_data[
        (processed_data["GC含量"] >= lower_bound)
        & (processed_data["GC含量"] <= upper_bound)
    ]

    # 采用箱线图法（IQR准则）清理半边在参考基因组上比对的比例

    q1 = processed_data["在参考基因组上比对的比例"].quantile(0.25)  # 计算下四分位数
    q3 = processed_data["在参考基因组上比对的比例"].quantile(0.75)  # 计算上四分位数
    iqr = q3 - q1  # 计算四分位距
    lower_bound = q1 - 1.5 * iqr  # 计算下限（Q1 - 1.5IQR）

    processed_data = processed_data[
        (processed_data["在参考基因组上比对的比例"] >= lower_bound)
    ]

    # 采用箱线图法（IQR准则）重复段读数比例

    q1 = processed_data["重复读段的比例"].quantile(0.25)  # 计算下四分位数
    q3 = processed_data["重复读段的比例"].quantile(0.75)  # 计算上四分位数
    iqr = q3 - q1  # 计算四分位距
    upper_bound = q3 + 1.5 * iqr  # 计算上限（Q3 + 1.5IQR）

    processed_data = processed_data[(processed_data["重复读段的比例"] <= upper_bound)]

    # 采用箱线图法（IQR准则）清理被过滤读段数比例

    q1 = processed_data["被过滤掉读段数的比例"].quantile(0.25)  # 计算下四分位数
    q3 = processed_data["被过滤掉读段数的比例"].quantile(0.75)  # 计算上四分位数
    iqr = q3 - q1  # 计算四分位距
    upper_bound = q3 + 1.5 * iqr  # 计算上限（Q3 + 1.5IQR）

    processed_data = processed_data[
        (processed_data["被过滤掉读段数的比例"] <= upper_bound)
    ]

    print("箱线图清理后数据形状: ", processed_data.shape)

    # 6. 将IVF妊娠情况转换为数值
    processed_data["IVF妊娠数值"] = processed_data["IVF妊娠"].apply(
        lambda x: 1
        if str(x) == "自然受孕"
        else 2
        if "IUI（人工授精）"
        else 3
        if "IVF（试管婴儿）"
        else 4
    )

    # 7. 计算Y染色体浓度达标情况
    processed_data["是否达标"] = processed_data["Y染色体浓度"].apply(
        lambda x: 1 if x >= default_threshold else 0
    )

    # 8. 计算怀孕次数
    processed_data["怀孕次数"] = processed_data["怀孕次数"].apply(
        lambda x: 3 if x == "≥3" else int(x)
    )

    print(f"预处理后数据形状: {processed_data.shape}")
    return processed_data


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
    if test_count > 3 and not qualified.empty:
        # 使用多项式拟合找出最早达标时间
        X = group["检测孕周"].values.reshape(-1, 1)
        y = group["Y染色体浓度"].values

        # 使用4次多项式拟合
        poly_individual = PolynomialFeatures(degree=3)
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

    # 情况2：数据量小于等于3，且有达标记录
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

    print("BMI分组数量: 5")
    return bmi_groups, group_stats


# 可视化结果
def visualize_results(bmi_groups, group_stats):
    """可视化结果"""

    # 创建图表
    plt.figure(figsize=(10, 10))

    # 1. BMI与达标时间的散点图，按分组着色

    # 获取有效的分组ID（确保索引存在）
    valid_group_ids = []
    for group_id in group_stats.index:
        if len(bmi_groups[bmi_groups["BMI分组"] == group_id]) > 0:
            valid_group_ids.append(group_id)

    for idx, group_id in enumerate(valid_group_ids):
        group_data = bmi_groups[bmi_groups["BMI分组"] == group_id]
        group_data.sort_values("达标时间")

        group_label = group_stats.loc[group_id].get("BMI分组", f"分组 {idx + 1}")

        # 前95%位置数据达标区间
        h = group_data["达标时间"].quantile(0.05)
        print(f"{group_label} 95%位置达标时间: {h}")
        plt.scatter(
            group_data["平均BMI"],
            group_data["达标时间"],
            alpha=0.6,
            label=f" {group_label} 95%达标时间：{h:.2f}周",
        )

    plt.xlabel("BMI")
    plt.ylabel("达标时间（周）")
    plt.title("BMI分组与最早达标时间的关系")
    plt.legend()
    plt.savefig("bmi_reach_time_scatter.png", dpi=300, bbox_inches="tight")
    plt.show()

    # 4. 分组统计信息表格
    plt.axis("tight")
    plt.axis("off")

    # 准备表格数据
    table_data = []
    for idx, group_id in enumerate(valid_group_ids):
        try:
            stats = group_stats.loc[group_id]
            group_label = group_stats.loc[group_id].get("BMI分组", f"分组 {idx + 1}")

            # 获取当前分组的数据
            group_data = bmi_groups[bmi_groups["BMI分组"] == group_id]

            # 计算达标时间前5%分位数
            time_5th_percentile = group_data["达标时间"].quantile(0.05)

            # 获取平均BMI
            avg_bmi = stats.get("平均BMI", 0)

            row = [
                group_label,
                f"{avg_bmi:.2f}",
                f"{time_5th_percentile:.2f}",
            ]
            table_data.append(row)
        except Exception as e:
            print(f"处理分组 {group_id} 时出错: {e}")
            continue

    # 创建表格
    if table_data:
        table = plt.table(
            cellText=table_data,
            colLabels=["BMI分组", "平均BMI", "达标时间前5%分位数"],
            cellLoc="center",
            loc="center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        plt.title("BMI分组统计信息")

    plt.tight_layout()
    plt.savefig("bmi_reach_time_scatter2.png", dpi=300, bbox_inches="tight")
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


def loss(b, individual_results, time_weight=0.99, quantile=0.05):
    """损失函数：计算每个分割区间内的孕妇Y染色体满足条件的前N%分位数加权和，聚类思想

    参数:
    b: BMI分割点列表，如 [28, 32, 36]
    individual_results: 包含每个孕妇平均BMI和达标时间的数据框
    time_weight: 时间损失的权重（范围0-1），默认为0.99
                - time_weight > 0.5: 时间损失目标优先于聚类损失目标
                - time_weight < 0.5: 聚类损失目标优先于时间损失目标
    quantile: 分位数参数，默认为0.05（5%）

    返回:
    归一化后的加权损失值（范围在0-1之间）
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

    length = []

    for i in range(len(b)):
        if i == 0:
            length.append(b[i] - 20)
        else:
            length.append(b[i] - b[i - 1])

    # 长度方差
    R = np.var(length)

    # 计算每个分组的前5%分位数和权重
    loss_value = 0
    # 聚类损失（组内方差之和）
    cluster_loss = 0

    for group_id in range(len(b) + 1):
        # 获取该分组的数据
        group_data = grouped_results[grouped_results["BMI分组"] == group_id]
        if len(group_data) == 0:
            continue

        # 计算该分组的前N%分位数（根据传入的quantile参数）
        quantile_value = group_data["达标时间"].quantile(quantile)

        # 计算权重（该分组人数占总人数的比例）
        weight = len(group_data) / total_count

        # 累加加权损失
        loss_value += quantile_value * weight

        # 计算组内BMI方差（聚类思想）
        if len(group_data) > 1:
            bmi_variance = group_data["平均BMI"].var()
            cluster_loss += bmi_variance * weight  # 加权组内方差
        else:
            cluster_loss += 0.01 * weight  # 单个样本的方差接近0，用0.01代替

    # 归一化三个变量
    # 1. 归一化达标时间前5%分位数的加权和
    # 假设达标时间范围在10到30周之间
    time_min, time_max = 10, 30
    normalized_loss_value = (loss_value - time_min) / (time_max - time_min)
    normalized_loss_value = max(0, min(1, normalized_loss_value))  # 确保在0-1范围内

    # 2. 归一化组内BMI方差的加权和
    # 计算个体结果中BMI的全局方差作为参考值
    global_bmi_variance = individual_results["平均BMI"].var()
    normalized_cluster_loss = (
        cluster_loss / global_bmi_variance if global_bmi_variance > 0 else 0
    )
    normalized_cluster_loss = max(0, min(1, normalized_cluster_loss))  # 确保在0-1范围内

    # 3. 归一化分割点之间长度的方差
    # 计算理论最大可能的方差值作为参考
    # 对于n个分割点，最大方差出现在分割点尽可能分散的情况下
    max_possible_length_var = np.var(
        [20 + (i + 1) * (20 / (len(b) + 1)) for i in range(len(b))]
    )
    normalized_R = R / max_possible_length_var if max_possible_length_var > 0 else 0
    normalized_R = max(float(0), min(float(1), float(normalized_R)))  # 确保在0-1范围内

    # 加权组合归一化后的损失值
    # 计算聚类和范围方差的组合权重
    other_weight = (1 - time_weight) / 2

    final_loss = (
        time_weight * normalized_loss_value
        + other_weight * normalized_cluster_loss
        + other_weight * normalized_R
    )

    return final_loss


def verify_different_quantiles(
    b, individual_results, time_weight=0.99, quantile_list=[0.01, 0.05, 0.1, 0.15, 0.2]
):
    """循环验证不同分位数参数的效果，并优化输出每组%位置的达标时间

    参数:
    b: BMI分割点列表，如 [28, 32, 36]
    individual_results: 包含每个孕妇平均BMI和达标时间的数据框
    time_weight: 时间损失的权重（范围0-1），默认为0.99
    quantile_list: 要测试的分位数列表，默认为[0.01, 0.05, 0.1, 0.15, 0.2]

    返回:
    不同分位数下的损失值和达标时间信息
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

    # 存储不同分位数下的结果
    results = {}

    # 输出表头
    print(f"{'分位数(%)':<12}{'加权达标时间':<15}{'总损失值':<12}")
    print("=" * 40)

    # 循环测试每个分位数
    for q in quantile_list:
        # 计算当前分位数下的损失值
        current_loss = loss(b, individual_results, time_weight, q)

        # 计算加权达标时间
        weighted_time = 0
        group_info = []

        for group_id in range(len(b) + 1):
            # 获取该分组的数据
            group_data = grouped_results[grouped_results["BMI分组"] == group_id]
            if len(group_data) == 0:
                continue

            # 计算该分组的分位数
            quantile_time = group_data["达标时间"].quantile(q)

            # 计算权重（该分组人数占总人数的比例）
            weight = len(group_data) / total_count

            # 累加加权时间
            weighted_time += quantile_time * weight

            # 记录分组信息
            bmi_min = group_data["平均BMI"].min() if len(group_data) > 0 else 0
            bmi_max = group_data["平均BMI"].max() if len(group_data) > 0 else 0
            group_info.append(
                {
                    "group_id": group_id,
                    "bmi_range": f"{bmi_min:.1f}-{bmi_max:.1f}",
                    "count": len(group_data),
                    "quantile_time": quantile_time,
                    "weight": weight,
                }
            )

        # 存储结果
        results[q] = {
            "loss": current_loss,
            "weighted_time": weighted_time,
            "group_info": group_info,
        }

        # 输出当前分位数的结果
        print(f"{q * 100:<12.1f}{weighted_time:<15.2f}{current_loss:<12.6f}")

        # 输出分组详情
        for info in group_info:
            print(
                f"  分组{info['group_id']} (BMI: {info['bmi_range']}): {info['count']}人, {q * 100:.1f}%位置达标时间 = {info['quantile_time']:.2f}周"
            )
        print()

    return results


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
    # 为每个分组创建BMI
    bmi_labels = []
    if len(optimized_b) > 0:
        bmi_labels.append(f"< {optimized_b[0]:.2f}")
        for i in range(len(optimized_b) - 1):
            bmi_labels.append(f"{optimized_b[i]:.2f} - {optimized_b[i + 1]:.2f}")
        bmi_labels.append(f">= {optimized_b[-1]:.2f}")
    else:
        bmi_labels.append("所有BMI")

    # 确保标签数量与分组数量匹配
    if len(bmi_labels) == len(group_stats):
        group_stats["BMI分组"] = bmi_labels
    else:
        print(f"警告: 标签数量({len(bmi_labels)})与分组数量({len(group_stats)})不匹配")
        # 创建与分组数量相同的标签
        group_stats["BMI分组"] = [f"分组 {i + 1}" for i in range(len(group_stats))]

    print(f"优化后的BMI分组数量: {len(group_stats)}")
    return bmi_groups, group_stats


def optimize_with_scipy(
    individual_results,
    n=3,
    search_range=(20, 40),
):
    """使用SciPy优化函数优化BMI分割点"""
    min_bmi, max_bmi = search_range

    # 初始解生成函数
    def generate_initial_solution():
        # 从individual_results中提取BMI数据
        bmi_data = individual_results["平均BMI"].values

        # 计算百分位数作为分割点
        # 例如，如果n=3，则计算25%、50%、75%分位数作为分割点
        # 这样可以确保每个组的人数大致相等
        percentiles = np.linspace(100 / (n + 1), 100 * n / (n + 1), n)
        initial = np.percentile(bmi_data, percentiles)

        # 确保分割点在合理范围内
        initial = np.clip(initial, min_bmi, max_bmi)

        return np.sort(initial)

    # 目标函数包装器（适配minimize要求）
    def objective_function(x):
        return loss(x, individual_results)

    # 边界条件：确保分割点在范围内且递增
    bounds = [(min_bmi + 0.5, max_bmi - 0.5) for _ in range(n)]

    # 使用SLSQP方法进行优化（支持边界约束）
    result = minimize(
        fun=objective_function,
        x0=generate_initial_solution(),
        method="SLSQP",
        bounds=bounds,
        options={"maxiter": 1000, "disp": True},
    )

    if result.success:
        optimized_b = np.sort(result.x)
        best_loss = result.fun
        print(f"优化成功，迭代次数: {result.nit}")
    else:
        print(f"优化失败: {result.message}")
        optimized_b = generate_initial_solution()
        best_loss = objective_function(optimized_b)

    return optimized_b, best_loss


# 误差分析函数
def error_analysis(
    processed_data, individual_results, optimized_b, threshold=default_threshold
):
    """分析检测误差对结果的影响"""
    print("\n=== 开始误差分析 ===")

    # 定义不同的误差水平
    error_levels = [0.01, 0.03, 0.05, 0.07, 0.1]  # 1%, 3%, 5%, 7%, 10%

    # 存储不同误差水平下的结果
    error_results = []

    # 训练原始模型用于比较
    original_model, original_poly = train_multivariate_model(processed_data)

    # 对每个误差水平进行分析
    for error_level in error_levels:
        print(f"\n分析误差水平: {error_level * 100:.0f}%")

        # 创建带有误差的数据副本
        data_with_error = processed_data.copy()

        # 模拟Y染色体浓度的测量误差（正态分布）
        np.random.seed(42)  # 保证结果可复现
        error_values = np.random.normal(
            loc=0, scale=error_level, size=len(data_with_error)
        )
        # 应用误差，确保浓度在合理范围内(0-1)
        data_with_error["Y染色体浓度"] = np.clip(
            data_with_error["Y染色体浓度"]
            + data_with_error["Y染色体浓度"] * error_values,
            0.001,  # 避免浓度为0
            0.99,  # 避免浓度为1
        )

        # 使用带误差的数据重新计算达标时间
        print("使用带误差的数据重新计算达标时间...")
        model_with_error, poly_with_error = train_multivariate_model(data_with_error)

        # 计算个体达标时间
        error_individual_results = data_with_error.groupby("孕妇代码").apply(
            lambda group: calculate_reach_time(
                group, threshold, model_with_error, poly_with_error
            )
        )

        # 转换为DataFrame
        error_individual_results_df = pd.DataFrame(
            list(error_individual_results), index=error_individual_results.index
        )

        # 添加平均BMI
        avg_bmi = data_with_error.groupby("孕妇代码")["孕妇BMI"].mean()
        error_individual_results_df["平均BMI"] = avg_bmi

        # 使用原始优化的分割点进行分组
        error_bmi_groups, error_group_stats = group_by_optimized_bmi(
            error_individual_results_df, optimized_b
        )

        # 计算原始和带误差数据的差异
        # 合并原始和误差结果以便比较
        merged_results = pd.merge(
            individual_results[["平均BMI", "达标时间"]],
            error_individual_results_df[["平均BMI", "达标时间"]],
            on="平均BMI",
            suffixes=["_original", "_with_error"],
            how="inner",
        )

        # 计算达标时间差异
        merged_results["time_diff"] = (
            merged_results["达标时间_with_error"] - merged_results["达标时间_original"]
        )

        # 统计差异信息
        avg_diff = merged_results["time_diff"].mean()
        std_diff = merged_results["time_diff"].std()

        # 计算误差对达标时间前5%分位数的影响
        original_5th_quantile = individual_results["达标时间"].quantile(0.05)
        error_5th_quantile = error_individual_results_df["达标时间"].quantile(0.05)
        quantile_diff = error_5th_quantile - original_5th_quantile

        # 计算误差对最佳NIPT时点的影响
        # 对于每个BMI分组，比较原始和带误差数据的最佳时点
        group_nipt_diff = []
        for group_id in error_group_stats.index:
            try:
                original_group = individual_results[
                    individual_results["平均BMI"].between(
                        error_group_stats.loc[group_id, "BMI最小值"],
                        error_group_stats.loc[group_id, "BMI最大值"],
                    )
                ]
                if len(original_group) > 0:
                    original_group_5th = original_group["达标时间"].quantile(0.05)
                    error_group_5th = error_group_stats.loc[
                        group_id, "达标时间5%分位数"
                    ]
                    group_diff = error_group_5th - original_group_5th
                    group_nipt_diff.append(group_diff)
            except Exception:
                continue

        avg_group_nipt_diff = np.mean(group_nipt_diff) if group_nipt_diff else 0

        # 计算原始数据在误差后数据的95%置信区间内的比例
        # 计算误差后数据的平均值和标准差
        error_mean = error_individual_results_df["达标时间"].mean()
        error_std = error_individual_results_df["达标时间"].std()

        # 使用t分布计算置信区间
        lower_bound = (
            error_mean
            - stats.t.ppf(0.975, len(error_individual_results_df) - 1) * error_std
        )
        upper_bound = (
            error_mean
            + stats.t.ppf(0.975, len(error_individual_results_df) - 1) * error_std
        )

        # 统计原始数据中落在置信区间内的比例
        within_confidence_count = individual_results[
            (individual_results["达标时间"] >= lower_bound)
            & (individual_results["达标时间"] <= upper_bound)
        ].shape[0]
        within_confidence_ratio = within_confidence_count / individual_results.shape[0]

        # 记录结果
        error_results.append(
            {
                "error_level": error_level,
                "avg_time_diff": avg_diff,
                "std_time_diff": std_diff,
                "quantile_diff": quantile_diff,
                "avg_group_nipt_diff": avg_group_nipt_diff,
                "error_individual_results": error_individual_results_df,
                "error_group_stats": error_group_stats,
                "within_confidence_ratio": within_confidence_ratio,
                "error_mean": error_mean,
                "error_std": error_std,
                "lower_bound": lower_bound,
                "upper_bound": upper_bound,
            }
        )

        print(f"平均达标时间差异: {avg_diff:.3f}周")
        print(f"达标时间标准差变化: {std_diff:.3f}周")
        print(f"达标时间前5%分位数差异: {quantile_diff:.3f}周")
        print(f"分组最佳NIPT时点平均差异: {avg_group_nipt_diff:.3f}周")

    print("\n=== 误差分析完成 ===")

    print("=== 总体95%置信区间分析结果 ===")
    print("95%置信区间定义：误差后数据的平均值 ± 1.96倍标准差")
    for i in error_results:
        print(f"误差水平: {i['error_level'] * 100:.0f}%")
        print(f"误差后数据的平均值: {i['error_mean']:.3f}周")
        print(f"误差后数据的标准差: {i['error_std']:.3f}周")
        print(f"95%置信区间: [{i['lower_bound']:.3f}, {i['upper_bound']:.3f}]周")
        print(
            f"原始数据在95%置信区间内的比例为: {i['within_confidence_ratio'] * 100:.2f}%"
        )
        if i["within_confidence_ratio"] >= 0.95:
            print("结论：该误差水平下，原始数据符合95%置信区间要求")
        else:
            print("结论：该误差水平下，原始数据不符合95%置信区间要求")

    return error_results


# 保存误差分析结果
def save_error_analysis_results(
    error_results, output_file="error_analysis_results.xlsx"
):
    """保存误差分析结果到Excel文件"""
    # 添加错误处理，确保error_results不为None
    if error_results is None:
        print("错误：error_results为None，无法保存结果")
        return

    # 检查error_results是否为空
    if not error_results:
        # 即使没有数据，也创建一个空的工作表以避免Excel错误
        with pd.ExcelWriter(output_file) as writer:
            empty_df = pd.DataFrame([["无误差分析结果"]], columns=["说明"])
            empty_df.to_excel(writer, sheet_name="误差分析汇总", index=False)
        print(f"已创建空的误差分析结果文件: {output_file}")
        return

    try:
        with pd.ExcelWriter(output_file) as writer:
            # 保存汇总统计
            summary_data = []
            for result in error_results:
                summary_data.append(
                    {
                        "误差水平(%)": result["error_level"] * 100,
                        "平均达标时间差异(周)": result["avg_time_diff"],
                        "达标时间标准差(周)": result["std_time_diff"],
                        "达标时间前5%分位数差异(周)": result["quantile_diff"],
                        "分组最佳NIPT时点平均差异(周)": result["avg_group_nipt_diff"],
                        "误差后数据平均值(周)": result["error_mean"],
                        "误差后数据标准差(周)": result["error_std"],
                        "95%置信区间下限(周)": result["lower_bound"],
                        "95%置信区间上限(周)": result["upper_bound"],
                        "原始数据在置信区间内比例(%)": result["within_confidence_ratio"]
                        * 100,
                    }
                )

            summary_df = pd.DataFrame(summary_data)
            summary_df.to_excel(writer, sheet_name="误差分析汇总", index=False)

            # 为每个误差水平保存详细分组统计
            for i, result in enumerate(error_results):
                sheet_name = f"误差_{result['error_level'] * 100:.0f}%_分组统计"
                result["error_group_stats"].to_excel(writer, sheet_name=sheet_name)

        print(f"误差分析结果已保存到 {output_file}")
    except Exception as e:
        print(f"保存误差分析结果时出错: {str(e)}")


# 主函数
def main(file_path="./data/附件.xlsx", threshold=default_threshold):
    # 执行分析流程
    print("=== 数据预处理阶段 ===")
    processed_data = load_and_preprocess_data(file_path)

    print("\n=== 计算个体达标时间 ===")
    individual_results = get_individual_reach_time(processed_data, threshold)

    print("\n=== 使用scipy优化算法优化BMI分割点 ===")
    optimized_b, best_loss = optimize_with_scipy(individual_results, n=3)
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
            [
                "平均BMI",
                "BMI范围",
                "平均达标时间",
                "达标时间5%分位数",
                "BMI分组",
            ]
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

    # 执行误差分析
    print("\n=== 执行误差分析 ===")
    error_results = error_analysis(
        processed_data, individual_results, optimized_b, threshold
    )
    save_error_analysis_results(error_results)


# 执行主函数
if __name__ == "__main__":
    main()
