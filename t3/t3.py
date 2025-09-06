import pandas as pd
from datetime import datetime, timedelta
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import pointbiserialr, chi2_contingency
from itertools import combinations
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import math
import random


# ---------------------- 数据预处理模块 ----------------------
def preprocess_data(file_path):
    """数据预处理：筛选男胎样本、计算达标时间、处理异常值"""
    # 读取数据
    data = pd.read_excel(file_path)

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

    # 5. 采用箱线图法（IQR准则）将GC含量异常值删除
    q1 = data["GC含量"].quantile(0.25)  # 计算下四分位数
    q3 = data["GC含量"].quantile(0.75)  # 计算上四分位数
    iqr = q3 - q1  # 计算四分位距
    lower_bound = q1 - 1.5 * iqr  # 计算下限（Q1 - 1.5IQR）
    upper_bound = q3 + 1.5 * iqr  # 计算上限（Q3 + 1.5IQR）
    data = data[(data["GC含量"] >= lower_bound) & (data["GC含量"] <= upper_bound)]
    print(f"清洗后数据形状: {data.shape}")

    # 筛选男胎样本（Y染色体浓度存在且合理的样本）
    male_fetus_df = data[data["Y染色体浓度"].notna() & (data["Y染色体浓度"] >= 0)]

    # 处理同一孕妇的多次检测数据，确定首次达标时间
    first_detection = []
    for pid, group in male_fetus_df.groupby("孕妇代码"):
        # 按孕周排序（确保孕周是数值类型才能正确排序）
        sorted_group = group.sort_values("检测孕周")
        # 找到首次Y染色体浓度≥4%的记录
        first_meet = sorted_group[sorted_group["Y染色体浓度"] >= 0.04]
        if not first_meet.empty:
            first_meet = first_meet.iloc[0]
            first_detection.append(
                {
                    "孕妇代码": pid,
                    "年龄": first_meet["年龄"],
                    "身高": first_meet["身高"],
                    "体重": first_meet["体重"],
                    "BMI": first_meet["孕妇BMI"],
                    "首次达标孕周": first_meet["检测孕周"],
                    "首次达标浓度": first_meet["Y染色体浓度"],
                    "生产次数": first_meet["生产次数"],
                    "IVF妊娠": 1 if first_meet["IVF妊娠"] == "IVF" else 0,
                }
            )
        else:
            # 未达标样本取最后一次检测数据
            last_record = sorted_group.iloc[-1]
            first_detection.append(
                {
                    "孕妇代码": pid,
                    "年龄": last_record["年龄"],
                    "身高": last_record["身高"],
                    "体重": last_record["体重"],
                    "BMI": last_record["孕妇BMI"],
                    "首次达标孕周": np.nan,  # 未达标
                    "首次达标浓度": last_record["Y染色体浓度"],
                    "生产次数": last_record["生产次数"],
                    "IVF妊娠": 1 if last_record["IVF妊娠"] == "IVF" else 0,
                }
            )

    return pd.DataFrame(first_detection)


# ---------------------- Simpson相关性分析模块 ----------------------
def simpson_correlation_analysis(df: pd.DataFrame) -> dict[str, dict]:
    """执行Simpson相关性分析，评估各因素与达标时间的关联

    Args:
        df: 包含分析数据的DataFrame，需包含目标变量"首次达标孕周"

    Returns:
        dict: 包含单因素分析和交互作用分析结果的字典
    """
    # 类型别名定义
    ResultsDict = dict[str, float | str | dict]

    # 定义分析变量（使用更清晰的变量名）
    continuous_vars = ["年龄", "身高", "体重", "BMI", "生产次数"]
    categorical_vars = ["IVF妊娠"]
    target_var = "首次达标孕周"

    # 初始化结果存储（使用类型提示）
    correlation_results: dict[str, ResultsDict] = {}
    interaction_results: dict[str, float] = {}

    # ---------------------- 连续变量分析 ----------------------
    for var in continuous_vars:
        valid_data = df[[var, target_var]].dropna()

        # 增加样本量检查的可读性
        MIN_SAMPLE_SIZE = 30
        if len(valid_data) < MIN_SAMPLE_SIZE:
            continue

        # 使用解包赋值提高可读性
        corr, p_value = pointbiserialr(valid_data[var], valid_data[target_var])

        correlation_results[var] = {
            "相关系数": round(float(corr), 4),
            "p值": round(float(p_value), 4),
            "显著性": "显著" if p_value < 0.05 else "不显著",
        }

    # ---------------------- 分类变量分析 ----------------------
    for var in categorical_vars:
        valid_data = df[[var, target_var]].dropna()

        if len(valid_data) < MIN_SAMPLE_SIZE:
            continue

        # 孕周分组逻辑（使用具名常量）
        GESTATION_BINS = [0, 12, 27, np.inf]
        GESTATION_LABELS = ["早期", "中期", "晚期"]

        valid_data["孕周分组"] = pd.cut(
            valid_data[target_var],
            bins=GESTATION_BINS,
            labels=GESTATION_LABELS,
        )

        # 卡方检验（添加observed参数消除警告）
        contingency = pd.crosstab(valid_data[var], valid_data["孕周分组"])
        chi2, p_value, _, _ = chi2_contingency(contingency, lambda_="log-likelihood")

        correlation_results[var] = {
            "卡方值": round(chi2, 4),
            "p值": round(p_value, 4),
            "显著性": "显著" if p_value < 0.05 else "不显著",
            "列联表": contingency.to_dict(),
        }

    # ---------------------- 交互作用分析 ----------------------
    for var1, var2 in combinations(continuous_vars, 2):
        valid_data = df[[var1, var2, target_var]].dropna()

        if len(valid_data) < 50:
            continue

        # 动态分箱逻辑（使用更安全的qcut参数）
        n_bins = 3
        safe_qcut_params = {"duplicates": "drop", "precision": 3, "retbins": False}

        try:
            valid_data[f"{var1}_group"] = pd.qcut(
                valid_data[var1], n_bins, **safe_qcut_params
            )
            valid_data[f"{var2}_group"] = pd.qcut(
                valid_data[var2], n_bins, **safe_qcut_params
            )
        except ValueError as e:
            # 分箱失败时跳过该变量对
            print(f"跳过 {var1}-{var2} 交互分析: {str(e)}")
            continue

        # 使用聚合函数提高可读性
        grouped_means = valid_data.groupby(
            [f"{var1}_group", f"{var2}_group"], observed=True
        )[target_var].agg(["mean", "count"])

        # 过滤样本量不足的分组
        grouped_means = grouped_means[grouped_means["count"] >= 5]

        if len(grouped_means) == 0:
            continue

        # 计算交互指数（添加空值保护）
        mean_var = grouped_means["mean"].astype(float).var(skipna=True)
        target_var_var = valid_data[target_var].astype(float).var()
        if target_var_var == 0 or np.isnan(target_var_var):
            interaction_index = np.nan
        else:
            interaction_index = mean_var / target_var_var
        interaction_results[f"{var1}_{var2}"] = (
            round(interaction_index, 4) if not np.isnan(interaction_index) else np.nan
        )

    return {"单因素分析": correlation_results, "交互作用分析": interaction_results}


# ---------------------- BMI分组优化模块 ----------------------
def loss(b, individual_results):
    """损失函数：计算BMI分组的加权损失值"""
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
    grouped_results["BMI分组"] = grouped_results["BMI"].apply(get_bmi_group)

    # 计算总人数
    total_count = len(grouped_results)

    # 计算分组长度
    lengths = []
    for i in range(len(b)):
        if i == 0:
            lengths.append(b[i] - grouped_results["BMI"].min())
        else:
            lengths.append(b[i] - b[i - 1])
    if len(b) > 0:
        lengths.append(grouped_results["BMI"].max() - b[-1])

    # 长度方差惩罚项
    R = np.var(lengths) if lengths else 0

    # 计算加权损失
    loss_value = 0
    for group_id in range(len(b) + 1):
        group_data = grouped_results[grouped_results["BMI分组"] == group_id]
        if len(group_data) == 0:
            continue

        # 计算该分组的前5%分位数
        quantile_5 = group_data["首次达标孕周"].quantile(0.05)
        # 权重为该分组人数占比
        weight = len(group_data) / total_count
        loss_value += quantile_5 * weight

    return loss_value + R * 75  # 加入长度方差惩罚


def simulated_annealing(individual_results, n=3):
    """模拟退火算法优化BMI分割点"""
    # 获取BMI范围
    min_bmi = individual_results["BMI"].min()
    max_bmi = individual_results["BMI"].max()

    # 生成初始解
    current_solution = [
        min_bmi + (max_bmi - min_bmi) / (n + 1) * (i + 1) for i in range(n)
    ]
    current_loss = loss(current_solution, individual_results)

    # 记录最优解
    best_solution = current_solution.copy()
    best_loss = current_loss

    # 模拟退火参数
    temp = 600.0
    cooling_rate = 0.95
    max_iterations = 1000

    for iteration in range(max_iterations):
        # 生成新解
        new_solution = current_solution.copy()
        index = random.randint(0, n - 1)

        # 随机调整分割点
        adjustment = (random.random() - 0.5) * temp * 0.1
        new_solution[index] += adjustment

        # 边界检查
        new_solution[index] = max(
            min_bmi + 0.1, min(new_solution[index], max_bmi - 0.1)
        )
        new_solution = sorted(new_solution)

        # 计算新损失
        new_loss = loss(new_solution, individual_results)
        loss_diff = new_loss - current_loss

        # 接受准则
        if loss_diff < 0 or random.random() < math.exp(-loss_diff / temp):
            current_solution = new_solution.copy()
            current_loss = new_loss

            if current_loss < best_loss:
                best_solution = current_solution.copy()
                best_loss = current_loss

        # 降温
        temp *= cooling_rate

        if iteration % 100 == 0:
            print(
                f"迭代 {iteration}, 当前损失: {current_loss:.4f}, 最优损失: {best_loss:.4f}"
            )

    return best_solution, best_loss


def optimize_bmi_groups(df):
    """基于模拟退火算法优化BMI分组"""
    # 使用模拟退火优化分割点
    print("使用模拟退火算法优化BMI分组...")
    optimized_b, best_loss = simulated_annealing(df, n=3)  # 3个分割点生成4个分组

    # 生成完整边界列表
    boundaries = [df["BMI"].min()] + optimized_b + [df["BMI"].max()]
    boundaries = sorted(list(set(boundaries)))  # 去重并排序

    print(f"优化后的BMI分割点: {[round(b, 2) for b in optimized_b]}")
    print(f"最优损失值: {best_loss:.4f}")

    return boundaries, df


# ---------------------- 最佳检测时点确定模块 ----------------------
def determine_optimal_timing(df, bmi_boundaries):
    """确定各BMI组的最佳检测时点"""
    # 创建BMI分组
    df["bmi_group"] = pd.cut(
        df["BMI"],
        bins=bmi_boundaries,
        labels=[
            f"[{bmi_boundaries[i]:.1f},{bmi_boundaries[i + 1]:.1f})"
            for i in range(len(bmi_boundaries) - 1)
        ],
    )

    # 按BMI组分析
    group_results = {}
    for group_name, group_data in df.groupby("bmi_group"):
        # 排除未达标样本
        valid_data = group_data.dropna(subset=["首次达标孕周"])

        if len(valid_data) < 10:  # 样本量不足
            group_results[group_name] = {
                "最佳孕周": np.nan,
                "达标比例": len(valid_data) / len(group_data),
                "平均达标浓度": group_data["首次达标浓度"].mean(),
                "样本量": len(group_data),
            }
            continue

        # 计算各孕周的风险值
        week_risk = {}
        for week in range(10, 26):  # 10-25周
            week_data = valid_data[valid_data["首次达标孕周"].between(week, week + 1)]
            if len(week_data) == 0:
                continue

            # 风险函数：结合孕周风险和浓度风险
            timing_risk = 1.0 if week <= 12 else 2.0 if week <= 27 else 5.0
            concentration_risk = (
                1.0 - week_data["首次达标浓度"].mean() / 0.04
            )  # 相对于4%的风险
            total_risk = timing_risk * concentration_risk

            week_risk[week] = {
                "风险值": total_risk,
                "达标比例": len(week_data) / len(valid_data),
                "平均浓度": week_data["首次达标浓度"].mean(),
            }

        # 找到风险最低的孕周
        if week_risk:
            optimal_week = min(week_risk, key=lambda x: week_risk[x]["风险值"])
            group_results[group_name] = {
                "最佳孕周": optimal_week,
                "风险值": week_risk[optimal_week]["风险值"],
                "达标比例": week_risk[optimal_week]["达标比例"],
                "平均达标浓度": week_risk[optimal_week]["平均浓度"],
                "样本量": len(group_data),
            }
        else:
            group_results[group_name] = {
                "最佳孕周": np.nan,
                "达标比例": len(valid_data) / len(group_data),
                "平均达标浓度": group_data["首次达标浓度"].mean(),
                "样本量": len(group_data),
            }

    return group_results, df


# ---------------------- 检测误差分析模块 ----------------------
def analyze_detection_error(
    df, optimal_timing, error_levels=[0.01, 0.03, 0.05, 0.07, 0.1]
):
    """分析检测误差对结果的影响"""
    error_impact = {}

    for error in error_levels:
        error_impact[f"误差率{error * 100}%"] = {}
        for group_name, group_info in optimal_timing.items():
            if pd.isna(group_info["最佳孕周"]):
                continue

            # 获取该组在最佳孕周的浓度数据
            group_data = df[df["bmi_group"] == group_name]
            week_data = group_data[
                group_data["首次达标孕周"].between(
                    group_info["最佳孕周"], group_info["最佳孕周"] + 1
                )
            ]["首次达标浓度"]

            if len(week_data) < 5:
                continue

            # 模拟误差（正态分布）
            np.random.seed(42)
            simulated_concentrations = week_data + np.random.normal(
                0, error, len(week_data)
            )

            # 计算假阴性和假阳性
            false_negatives = np.mean(
                simulated_concentrations < 0.04
            )  # 实际达标但模拟未达标
            false_positives = (
                np.mean(simulated_concentrations >= 0.04)
                if group_info["达标比例"] < 1
                else 0
            )

            error_impact[f"误差率{error * 100}%"][group_name] = {
                "假阴性率": round(false_negatives, 4),
                "假阳性率": round(false_positives, 4),
                "风险增加倍数": round(
                    1 + false_negatives * 3 + false_positives, 2
                ),  # 假阴性风险权重更高
            }

    return error_impact


# ---------------------- 主函数 ----------------------
def main(file_path):
    # 1. 数据预处理
    print("1. 数据预处理中...")
    processed_data = preprocess_data(file_path)
    print(f"预处理完成，有效样本数: {len(processed_data)}")

    # 2. Simpson相关性分析
    print("\n2. 执行Simpson相关性分析...")
    corr_results = simpson_correlation_analysis(processed_data)
    print("相关性分析完成，关键因素显著性:")
    for factor, result in corr_results["单因素分析"].items():
        print(f"  {factor}: {result['显著性']} (p值: {result['p值']})")

    # 3. BMI分组
    print("\n3. 确定BMI最佳分组...")
    bmi_boundaries, data_with_cluster = optimize_bmi_groups(processed_data)
    print(f"BMI分组边界: {[round(b, 1) for b in bmi_boundaries]}")

    # 4. 确定最佳检测时点
    print("\n4. 计算各BMI组最佳检测时点...")
    optimal_timing, data_with_groups = determine_optimal_timing(
        data_with_cluster, bmi_boundaries
    )
    print("各BMI组最佳检测时点:")
    for group, result in optimal_timing.items():
        print(
            f"  {group}: 最佳孕周 {result['最佳孕周']:.1f}, 达标比例 {result['达标比例']:.2%}, 样本量 {result['样本量']}"
        )

    # 5. 检测误差分析
    print("\n5. 分析检测误差影响...")
    error_impact = analyze_detection_error(data_with_groups, optimal_timing)
    print("不同误差率下的风险增加倍数:")
    for error_level, impact in error_impact.items():
        print(f"  {error_level}:")
        for group, metrics in impact.items():
            print(f"    {group}: {metrics['风险增加倍数']}倍")

    # 6. 结果保存
    print("\n6. 保存分析结果...")
    results = {
        "相关性分析": corr_results,
        "BMI分组边界": bmi_boundaries,
        "最佳检测时点": optimal_timing,
        "误差影响分析": error_impact,
    }
    pd.DataFrame(results["最佳检测时点"]).T.to_excel("最佳检测时点结果.xlsx")
    print("分析完成，结果已保存至'最佳检测时点结果.xlsx'")

    return results


if __name__ == "__main__":
    # 替换为实际数据文件路径
    data_file_path = "./data/附件.xlsx"  # 请将此处替换为附件数据的实际路径
    main(data_file_path)
