from pandas import read_excel, DataFrame, ExcelWriter
from datetime import datetime, timedelta
from matplotlib import pyplot as plt
from sklearn.linear_model import LinearRegression
import numpy as np
from scipy import stats
from sklearn.cluster import KMeans
import warnings

warnings.filterwarnings("ignore")

# 设置中文显示
plt.rcParams["font.sans-serif"] = ["SimHei", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False  # 解决负号显示问题

# 读取数据
data = read_excel("./data/附件.xlsx", sheet_name="男胎检测数据")
print(f"原始数据形状: {data.shape}")


# 数据预处理函数
def preprocess_data(data: DataFrame):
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
    data["孕周"] = [i / 7 for i in days]

    # 5. 遵循3σ法制将GC含量异常值删除
    mean = data["GC含量"].mean()
    std = data["GC含量"].std()
    data = data[(data["GC含量"] >= mean - 3 * std) & (data["GC含量"] <= mean + 3 * std)]

    # 过滤BMI小于20的数据
    data.drop(data[data["孕妇BMI"] < 20].index, inplace=True)

    return data


# 问题2解决方案：BMI分组与最佳NIPT时点分析
def analyze_bmi_groups(data):
    # 1. 对BMI进行聚类分析以确定合理分组
    bmi_values = data["孕妇BMI"].values.reshape(-1, 1)

    # 使用K-means聚类确定BMI分组
    kmeans = KMeans(n_clusters=3, random_state=42)
    data["BMI分组"] = kmeans.fit_predict(bmi_values)

    # 获取每组的BMI区间
    groups = []
    for i in range(3):
        group_data = data[data["BMI分组"] == i]
        min_bmi = group_data["孕妇BMI"].min()
        max_bmi = group_data["孕妇BMI"].max()
        groups.append((min_bmi, max_bmi, group_data))

    # 按BMI从小到大排序分组
    groups.sort(key=lambda x: x[0])

    # 2. 为每组确定最佳NIPT时点
    results = []
    for idx, (min_bmi, max_bmi, group_data) in enumerate(groups):
        # 分析Y染色体浓度随孕周的变化趋势
        # 找出Y染色体浓度首次达到或超过4%的孕周
        earliest_weeks = []

        # 按孕妇分组分析
        for _, group in group_data.groupby("孕妇代码"):
            # 按孕周排序
            sorted_group = group.sort_values("孕周")
            # 查找首次Y染色体浓度>=4%的记录
            threshold_reached = sorted_group[sorted_group["Y染色体浓度"] >= 0.04]
            if not threshold_reached.empty:
                earliest_week = threshold_reached["孕周"].min()
                earliest_weeks.append(earliest_week)
        # 计算该组的最佳检测时点（考虑潜在风险最小）
        if earliest_weeks:
            # 最佳时点设为略晚于平均首次达标时间，以降低假阴性风险
            avg_earliest_week = np.mean(earliest_weeks)
            best_nipt_time = max(
                12, float(avg_earliest_week + 0.5)
            )  # 确保不早于12周，加0.5周作为安全边际
        else:
            # 如果没有数据达到阈值，设为推荐的最晚时间
            best_nipt_time = 22

        results.append(
            {
                "组别": idx + 1,
                "BMI区间": f"{min_bmi:.2f}-{max_bmi:.2f}",
                "平均首次达标孕周": np.mean(earliest_weeks) if earliest_weeks else "无",
                "最佳NIPT时点(周)": best_nipt_time,
            }
        )

    # 3. 分析检测误差对结果的影响
    error_analysis = analyze_detection_error(data)

    return results, error_analysis


# 分析检测误差对结果的影响
def analyze_detection_error(data):
    # 1. 计算Y染色体浓度的测量误差（标准差）
    error_results = {}

    # 按孕妇分组，计算同一孕妇多次检测的Y染色体浓度标准差
    for code, group in data.groupby("孕妇代码"):
        if len(group) > 1:
            y_conc_std = group["Y染色体浓度"].std()
            if code not in error_results:
                error_results[code] = []
            error_results[code].append(y_conc_std)

    # 计算总体平均测量误差
    all_errors = [np.mean(errors) for errors in error_results.values() if errors]
    avg_error = np.mean(all_errors) if all_errors else 0

    # 2. 分析误差与BMI的关系
    bmi_error_data = []
    for code, group in data.groupby("孕妇代码"):
        if len(group) > 1:
            avg_bmi = group["孕妇BMI"].mean()
            avg_error = group["Y染色体浓度"].std()
            bmi_error_data.append((avg_bmi, avg_error))

    # 相关性分析
    if len(bmi_error_data) > 1:
        bmis, errors = zip(*bmi_error_data)
        correlation, p_value = stats.pearsonr(bmis, errors)
    else:
        correlation, p_value = 0, 1

    # 3. 评估误差对达标时间判断的影响
    # 计算考虑误差后的达标时间不确定性
    uncertainty_analysis = []
    for _, group in data.groupby("孕妇代码"):
        if len(group) > 1:
            sorted_group = group.sort_values("孕周")
            y_conc_std = sorted_group["Y染色体浓度"].std()
            threshold_reached = sorted_group[sorted_group["Y染色体浓度"] >= 0.04]
            if not threshold_reached.empty:
                earliest_week = threshold_reached["孕周"].min()
                # 考虑误差，调整达标阈值
                adjusted_threshold = 0.04 + 1.96 * y_conc_std  # 95%置信区间上限
                adjusted_reached = sorted_group[
                    sorted_group["Y染色体浓度"] >= adjusted_threshold
                ]
                if not adjusted_reached.empty:
                    adjusted_week = adjusted_reached["孕周"].min()
                    uncertainty = adjusted_week - earliest_week
                    uncertainty_analysis.append(uncertainty)

    avg_uncertainty = np.mean(uncertainty_analysis) if uncertainty_analysis else 0

    return {
        "平均测量误差": avg_error,
        "BMI与误差相关性": correlation,
        "相关性P值": p_value,
        "平均达标时间不确定性(周)": avg_uncertainty,
    }


# 可视化BMI分组和最佳NIPT时点
def visualize_results(data, groups_result):
    # 1. 绘制BMI分布图和分组
    plt.figure(figsize=(12, 8))

    # BMI分布直方图
    plt.subplot(2, 2, 1)
    plt.hist(data["孕妇BMI"], bins=20, alpha=0.7, color="skyblue", edgecolor="black")
    plt.title("孕妇BMI分布")
    plt.xlabel("BMI")
    plt.ylabel("频数")

    # 2. 绘制Y染色体浓度随孕周变化及分组情况
    plt.subplot(2, 2, 2)
    colors = ["r", "g", "b"]
    for idx, group_info in enumerate(groups_result):
        min_bmi = float(group_info["BMI区间"].split("-")[0])
        max_bmi = float(group_info["BMI区间"].split("-")[1])
        group_data = data[(data["孕妇BMI"] >= min_bmi) & (data["孕妇BMI"] <= max_bmi)]
        for _, patient_data in group_data.groupby("孕妇代码"):
            sorted_data = patient_data.sort_values("孕周")
            plt.scatter(
                sorted_data["孕周"],
                sorted_data["Y染色体浓度"],
                c=colors[idx],
                alpha=0.3,
            )
            plt.plot(
                sorted_data["孕周"],
                sorted_data["Y染色体浓度"],
                c=colors[idx],
                alpha=0.2,
            )

    # 添加4%阈值线
    plt.axhline(y=0.04, color="black", linestyle="--", label="4%阈值")
    plt.title("不同BMI组Y染色体浓度随孕周变化")
    plt.xlabel("孕周")
    plt.ylabel("Y染色体浓度")
    plt.legend(["低BMI组", "中BMI组", "高BMI组", "4%阈值"])

    # 3. 绘制最佳NIPT时点建议
    plt.subplot(2, 2, 3)
    groups = [f"组{i + 1}\n{group['BMI区间']}" for i, group in enumerate(groups_result)]
    best_times = [group["最佳NIPT时点(周)"] for group in groups_result]
    plt.bar(groups, best_times, color=["green", "yellow", "red"])
    plt.title("各组最佳NIPT检测时点建议")
    plt.ylabel("孕周")

    # 4. 绘制误差分析结果
    plt.subplot(2, 2, 4)
    bmi_values = []
    error_values = []
    for code, group in data.groupby("孕妇代码"):
        if len(group) > 1:
            bmi_values.append(group["孕妇BMI"].mean())
            error_values.append(group["Y染色体浓度"].std())

    plt.scatter(bmi_values, error_values, alpha=0.7, color="purple")
    plt.title("BMI与检测误差关系")
    plt.xlabel("BMI")
    plt.ylabel("Y染色体浓度标准差")

    plt.tight_layout()
    plt.savefig("bmi_nipt_analysis.png")
    plt.show()


# 导出每个孕妇最早的Y染色体浓度达标的时间到Excel
def export_earliest_y_chromosome_detection(data):
    # 创建结果列表
    results = []

    # 按孕妇分组分析
    for code, group in data.groupby("孕妇代码"):
        # 按孕周排序
        sorted_group = group.sort_values("孕周")
        # 查找首次Y染色体浓度>=4%的记录
        threshold_reached = sorted_group[sorted_group["Y染色体浓度"] >= 0.04]
        if not threshold_reached.empty:
            earliest_record = threshold_reached.iloc[0]
            results.append(
                {
                    "孕妇代码": code,
                    "最早达标孕周": earliest_record["孕周"],
                    "检测日期": earliest_record["检测日期"],
                    "Y染色体浓度": earliest_record["Y染色体浓度"],
                    "孕妇BMI": earliest_record["孕妇BMI"],
                    "检测孕周": earliest_record["检测孕周"],
                }
            )
        else:
            # 如果没有达标记录，仍添加孕妇信息
            results.append(
                {
                    "孕妇代码": code,
                    "最早达标孕周": None,
                    "检测日期": None,
                    "Y染色体浓度": None,
                    "孕妇BMI": group["孕妇BMI"].mean(),
                    "检测孕周": None,
                }
            )

    # 创建DataFrame
    result_df = DataFrame(results)
    result_df.dropna(inplace=True)

    plt.scatter(result_df["孕妇BMI"], result_df["最早达标孕周"])
    plt.xlabel("孕妇BMI")
    plt.ylabel("最早达标孕周")
    plt.title("孕妇BMI与最早达标孕周关系")
    plt.show()

    # 导出到Excel
    output_path = "./孕妇Y染色体达标时间分析.xlsx"
    result_df.to_excel(output_path, index=False)
    print(f"\n已成功导出每个孕妇最早的Y染色体浓度达标时间到: {output_path}")


# 主函数
def main():
    # 预处理数据
    processed_data = preprocess_data(data.copy())
    print(f"预处理后数据形状: {processed_data.shape}")

    # 分析BMI分组和最佳NIPT时点
    groups_result, error_analysis = analyze_bmi_groups(processed_data)

    # 输出结果
    print("\nBMI分组及最佳NIPT时点分析结果:")
    for group in groups_result:
        print(
            f"组别 {group['组别']}: BMI区间 {group['BMI区间']}, 最佳NIPT时点 {group['最佳NIPT时点(周)']}周"
        )

    print("\n检测误差分析结果:")
    print(f"平均测量误差: {error_analysis['平均测量误差']:.4f}")
    print(
        f"BMI与误差相关性: {error_analysis['BMI与误差相关性']:.4f} (p值: {error_analysis['相关性P值']:.4f})"
    )
    print(f"平均达标时间不确定性: {error_analysis['平均达标时间不确定性(周)']:.2f}周")

    # 导出每个孕妇最早的Y染色体浓度达标时间到Excel
    export_earliest_y_chromosome_detection(processed_data)

    # 可视化结果
    visualize_results(processed_data, groups_result)


if __name__ == "__main__":
    main()
