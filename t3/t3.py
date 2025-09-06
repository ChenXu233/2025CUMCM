import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from datetime import datetime, timedelta
import warnings
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score
from scipy.stats import pearsonr, spearmanr

warnings.filterwarnings("ignore")
# 设置中文显示
plt.rcParams["font.sans-serif"] = ["SimHei", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False

# 全局设置
default_threshold = 0.04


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


def calculate_reach_time(processed_data):
    """计算每个孕妇的最早达标时间"""
    # 按孕妇代码分组
    grouped = processed_data.groupby("孕妇代码")

    results = []

    for _, group in grouped:
        # 获取该孕妇的基本信息
        avg_bmi = group["孕妇BMI"].mean()
        age = group["年龄"].iloc[0]
        height = group["身高"].iloc[0]
        weight = group["体重"].mean()
        ivf = group["IVF妊娠数值"].iloc[0]
        pregnancy_count = group["怀孕次数"].iloc[0]
        delivery_count = group["生产次数"].iloc[0]
        # 筛选出达标的记录
        qualified = group[group["是否达标"] == 1]

        if not qualified.empty:
            # 获取最早达标时间
            earliest_reach_time = qualified["检测孕周"].min()

        else:
            earliest_reach_time = np.nan

        results.append(
            {
                "孕妇代码": group["孕妇代码"].iloc[0],
                "年龄": age,
                "身高": height,
                "体重": weight,
                "BMI": avg_bmi,
                "IVF妊娠": ivf,
                "怀孕次数": pregnancy_count,
                "生产次数": delivery_count,
                "最早达标时间": earliest_reach_time,
                "检测次数": len(group),
            }
        )

    individual_results = pd.DataFrame(results)
    print(f"计算出个体结果的孕妇数量: {len(individual_results)}")
    return individual_results


def simpson_correlation_analysis(individual_results):
    """执行辛普森相关性分析"""
    print("=== 执行辛普森相关性分析 ===")

    # 选择要分析的因素
    factors = [
        "年龄",
        "身高",
        "体重",
        "BMI",
        "IVF妊娠",
        "怀孕次数",
        "生产次数",
    ]
    target_vars = ["最早达标时间"]

    # 存储相关性结果
    correlation_results = []

    # 计算每个因素与目标变量的相关性
    for factor in factors:
        for target in target_vars:
            # 过滤掉有缺失值的行
            valid_data = individual_results.dropna(subset=[factor, target])

            if len(valid_data) > 3:  # 确保有足够的数据点
                # 皮尔逊相关系数
                pearson_corr, pearson_p = pearsonr(
                    valid_data[factor], valid_data[target]
                )
                # 斯皮尔曼相关系数
                spearman_corr, spearman_p = spearmanr(
                    valid_data[factor], valid_data[target]
                )

                correlation_results.append(
                    {
                        "因素": factor,
                        "目标变量": target,
                        "皮尔逊相关系数": pearson_corr,
                        "皮尔逊P值": pearson_p,
                        "斯皮尔曼相关系数": spearman_corr,
                        "斯皮尔曼P值": spearman_p,
                        "数据点数量": len(valid_data),
                    }
                )

    factor_correlations = pd.DataFrame(correlation_results)
    print("辛普森相关性分析完成")
    return factor_correlations


def perform_stratified_analysis(
    individual_results, stratification_factor, strata_count=3
):
    """执行分层分析，检测辛普森悖论"""
    print(f"=== 执行分层分析（按{stratification_factor}分层）===")

    # 创建分层列
    data = individual_results.dropna(
        subset=[stratification_factor, "最早达标时间"]
    ).copy()
    data[f"{stratification_factor}_分层"] = pd.qcut(
        data[stratification_factor], strata_count, labels=False
    )

    # 存储分层分析结果
    stratified_results = []

    # 总体相关性
    overall_pearson, overall_pearson_p = pearsonr(data["BMI"], data["最早达标时间"])
    overall_spearman, overall_spearman_p = spearmanr(data["BMI"], data["最早达标时间"])

    stratified_results.append(
        {
            "分层": "总体",
            f"{stratification_factor}_范围": "全部",
            "样本数量": len(data),
            "BMI与达标时间皮尔逊相关": overall_pearson,
            "BMI与达标时间皮尔逊P值": overall_pearson_p,
            "BMI与达标时间斯皮尔曼相关": overall_spearman,
            "BMI与达标时间斯皮尔曼P值": overall_spearman_p,
        }
    )

    # 按分层计算相关性
    for strata in sorted(data[f"{stratification_factor}_分层"].unique()):
        strata_data = data[data[f"{stratification_factor}_分层"] == strata]

        if len(strata_data) > 3:
            # 计算分层内的相关性
            strata_pearson, strata_pearson_p = pearsonr(
                strata_data["BMI"], strata_data["最早达标时间"]
            )
            strata_spearman, strata_spearman_p = spearmanr(
                strata_data["BMI"], strata_data["最早达标时间"]
            )

            # 计算分层范围
            min_val = strata_data[stratification_factor].min()
            max_val = strata_data[stratification_factor].max()

            stratified_results.append(
                {
                    "分层": strata,
                    f"{stratification_factor}_范围": f"{min_val:.2f}-{max_val:.2f}",
                    "样本数量": len(strata_data),
                    "BMI与达标时间皮尔逊相关": strata_pearson,
                    "BMI与达标时间皮尔逊P值": strata_pearson_p,
                    "BMI与达标时间斯皮尔曼相关": strata_spearman,
                    "BMI与达标时间斯皮尔曼P值": strata_spearman_p,
                }
            )

    simpson_results = pd.DataFrame(stratified_results)
    print("分层分析完成")
    return simpson_results


def multivariate_regression_analysis(individual_results):
    """执行多元回归分析，综合考虑所有因素"""
    print("=== 执行多元回归分析 ===")

    # 准备数据
    regression_data = individual_results.dropna(
        subset=[
            "年龄",
            "身高",
            "体重",
            "BMI",
            "IVF妊娠",
            "怀孕次数",
            "生产次数",
            "最早达标时间",
        ]
    ).copy()

    # 选择特征和目标变量
    X = regression_data[
        [
            "年龄",
            "身高",
            "体重",
            "BMI",
            "IVF妊娠",
            "怀孕次数",
            "生产次数",
        ]
    ]
    y = regression_data["最早达标时间"]

    # 标准化特征
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 分割训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.3, random_state=42
    )

    # 训练线性回归模型
    model = LinearRegression()
    model.fit(X_train, y_train)

    # 评估模型
    train_score = model.score(X_train, y_train)
    test_score = model.score(X_test, y_test)

    # 获取特征重要性（系数）
    feature_importance = pd.DataFrame(
        {
            "特征": [
                "年龄",
                "身高",
                "体重",
                "BMI",
                "IVF妊娠",
                "怀孕次数",
                "生产次数",
            ],
            "系数": model.coef_,
            "绝对值系数": np.abs(model.coef_),
        }
    ).sort_values("绝对值系数", ascending=False)

    print(f"模型训练R²得分: {train_score:.4f}")
    print(f"模型测试R²得分: {test_score:.4f}")
    print("特征重要性排序:")
    print(feature_importance)

    regression_results = {
        "model": model,
        "scaler": scaler,
        "train_score": train_score,
        "test_score": test_score,
        "feature_importance": feature_importance,
    }

    return regression_results


def analyze_detection_error_impact(
    processed_data, error_levels=[0.01, 0.02, 0.03, 0.04, 0.05]
):
    """分析检测误差对结果的影响"""
    print("=== 分析检测误差对结果的影响 ===")

    # 创建原始数据的副本
    error_analysis_data = processed_data.copy()

    # 存储不同误差水平的结果
    error_impact_results = []

    for error in error_levels:
        print(f"分析误差水平: ±{error:.2%}")

        # 为Y染色体浓度添加随机误差
        np.random.seed(42)  # 保证结果可重现
        error_data = error_analysis_data.copy()

        # 添加高斯分布的随机误差
        noise = np.random.normal(0, error, size=len(error_data))
        error_data["Y染色体浓度_带误差"] = error_data["Y染色体浓度"] + noise

        # 确保浓度在合理范围内
        error_data["Y染色体浓度_带误差"] = np.clip(
            error_data["Y染色体浓度_带误差"], 0, 1
        )

        # 重新计算达标情况
        error_data["是否达标_带误差"] = error_data["Y染色体浓度_带误差"].apply(
            lambda x: 1 if x >= default_threshold else 0
        )

        # 计算误差前后达标情况的一致性
        consistency = (error_data["是否达标"] == error_data["是否达标_带误差"]).mean()

        # 按孕妇分组，计算误差对达标时间的影响
        grouped = error_data.groupby("孕妇代码")

        reach_time_differences = []

        for _, group in grouped:
            # 原始达标时间
            original_qualified = group[group["是否达标"] == 1]
            if not original_qualified.empty:
                original_reach_time = original_qualified["检测孕周"].min()
            else:
                original_reach_time = np.nan

            # 带误差的达标时间
            error_qualified = group[group["是否达标_带误差"] == 1]
            if not error_qualified.empty:
                error_reach_time = error_qualified["检测孕周"].min()
            else:
                error_reach_time = np.nan

            # 计算差异
            if pd.notna(original_reach_time) and pd.notna(error_reach_time):
                difference = error_reach_time - original_reach_time
                reach_time_differences.append(difference)

        # 计算统计指标
        if reach_time_differences:
            avg_diff = np.mean(reach_time_differences)
            std_diff = np.std(reach_time_differences)
            abs_diff = np.mean(np.abs(reach_time_differences))
        else:
            avg_diff = std_diff = abs_diff = np.nan

        error_impact_results.append(
            {
                "误差水平": error,
                "达标判定一致性": consistency,
                "平均达标时间差异(周)": avg_diff,
                "达标时间差异标准差": std_diff,
                "平均绝对差异(周)": abs_diff,
            }
        )

    error_impact_results_df = pd.DataFrame(error_impact_results)
    print("检测误差影响分析完成")
    return error_impact_results_df


def visualize_correlation_results(
    factor_correlations, individual_results, regression_results=None
):
    """可视化相关性分析结果"""
    print("=== 可视化相关性分析结果 ===")

    # 创建画布
    plt.figure(figsize=(18, 16))

    # 1. 所有因素之间的相关性矩阵热图 (n*n方格形式)
    plt.subplot(2, 2, 1)

    # 选择要分析的所有因素
    factors = [
        "年龄",
        "身高",
        "体重",
        "BMI",
        "IVF妊娠",
        "怀孕次数",
        "生产次数",
        "最早达标时间",
    ]

    # 提取因素数据，去除缺失值
    factors_data = individual_results[factors].dropna()

    # 计算所有因素之间的皮尔逊相关系数
    correlation_matrix = factors_data.corr(method="pearson")

    # 创建n*n方格形式的热图
    mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))  # 可选：只显示下三角
    sns.heatmap(
        correlation_matrix,
        annot=True,
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        cbar_kws={"shrink": 0.8},
        annot_kws={"size": 10},  # 设置注释字体大小
        mask=mask,  # 可选：取消注释以只显示下三角
    )
    plt.title("所有因素之间的皮尔逊相关系数矩阵")
    plt.xticks(rotation=45, ha="right")  # 旋转x轴标签以避免重叠

    # 2. BMI与达标时间的散点图
    plt.subplot(2, 2, 2)
    valid_data = individual_results.dropna(subset=["BMI", "最早达标时间"])
    sns.scatterplot(x="BMI", y="最早达标时间", data=valid_data)
    sns.regplot(x="BMI", y="最早达标时间", data=valid_data, scatter=False, color="red")
    plt.title("BMI与最早达标时间的关系")
    plt.xlabel("BMI")
    plt.ylabel("最早达标时间（周）")

    # 3. 年龄与达标时间的散点图
    plt.subplot(2, 2, 3)
    valid_data = individual_results.dropna(subset=["年龄", "最早达标时间"])
    sns.scatterplot(x="年龄", y="最早达标时间", data=valid_data)
    sns.regplot(
        x="年龄", y="最早达标时间", data=valid_data, scatter=False, color="blue"
    )
    plt.title("年龄与最早达标时间的关系")
    plt.xlabel("年龄")
    plt.ylabel("最早达标时间（周）")

    # 4. 特征重要性条形图
    if regression_results is not None:
        plt.subplot(2, 2, 4)
        importance = regression_results["feature_importance"]
        sns.barplot(x="系数", y="特征", data=importance, palette="viridis")
        plt.title("多元回归模型中的特征重要性")
        plt.xlabel("回归系数")

    plt.tight_layout()
    plt.savefig("correlation_analysis.png", dpi=300, bbox_inches="tight")
    plt.show()


def visualize_simpson_results(simpson_results):
    """可视化辛普森分析结果"""
    # 创建画布
    plt.figure(figsize=(12, 6))

    # 绘制分层相关性结果
    strata_data = simpson_results[simpson_results["分层"] != "总体"]
    overall_data = simpson_results[simpson_results["分层"] == "总体"].iloc[0]

    plt.bar(
        strata_data["分层"].astype(str),
        strata_data["BMI与达标时间皮尔逊相关"],
        label="分层相关性",
        color="lightblue",
    )
    plt.axhline(
        y=overall_data["BMI与达标时间皮尔逊相关"],
        color="red",
        linestyle="--",
        label=f"总体相关性: {overall_data['BMI与达标时间皮尔逊相关']:.3f}",
    )

    plt.title("辛普森悖论分析：分层与总体相关性比较")
    plt.xlabel("分层")
    plt.ylabel("BMI与达标时间的皮尔逊相关系数")
    plt.legend()

    plt.tight_layout()
    plt.savefig("simpson_analysis.png", dpi=300, bbox_inches="tight")
    plt.show()


def visualize_error_impact(error_impact_results_df):
    """可视化检测误差影响分析结果"""
    # 创建画布
    plt.figure(figsize=(12, 6))

    # 创建双Y轴图
    ax1 = plt.gca()
    ax2 = ax1.twinx()

    # 绘制达标判定一致性
    sns.lineplot(
        x="误差水平",
        y="达标判定一致性",
        data=error_impact_results_df,
        marker="o",
        ax=ax1,
        color="blue",
        label="达标判定一致性",
    )

    # 绘制平均绝对差异
    sns.lineplot(
        x="误差水平",
        y="平均绝对差异(周)",
        data=error_impact_results_df,
        marker="s",
        ax=ax2,
        color="red",
        label="平均绝对差异",
    )

    ax1.set_xlabel("检测误差水平")
    ax1.set_ylabel("达标判定一致性", color="blue")
    ax2.set_ylabel("平均绝对差异(周)", color="red")
    ax1.set_title("检测误差对结果的影响")

    # 合并图例
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")

    plt.tight_layout()
    plt.savefig("error_impact_analysis.png", dpi=300, bbox_inches="tight")
    plt.show()


def save_results(
    processed_data,
    individual_results,
    factor_correlations,
    simpson_results=None,
    regression_results=None,
    error_impact_results_df=None,
    output_file="simpson_correlation_results.xlsx",
):
    """保存分析结果到Excel文件"""
    print(f"=== 保存结果到 {output_file} ===")

    with pd.ExcelWriter(output_file) as writer:
        # 保存预处理后的数据
        if processed_data is not None:
            processed_data.to_excel(writer, sheet_name="预处理数据", index=False)

        # 保存个体结果
        if individual_results is not None:
            individual_results.to_excel(writer, sheet_name="个体结果", index=False)

        # 保存相关性分析结果
        if factor_correlations is not None:
            factor_correlations.to_excel(writer, sheet_name="相关性分析", index=False)

        # 保存辛普森分析结果
        if simpson_results is not None:
            simpson_results.to_excel(writer, sheet_name="辛普森分析", index=False)

        # 保存回归分析结果
        if regression_results is not None:
            regression_results["feature_importance"].to_excel(
                writer, sheet_name="回归分析", index=False
            )

        # 保存误差影响分析结果
        if error_impact_results_df is not None:
            error_impact_results_df.to_excel(writer, sheet_name="误差影响", index=False)

    print(f"结果已保存到 {output_file}")


# 主函数
def main(file_path="./data/附件.xlsx"):
    """主函数"""
    # 1. 加载和预处理数据
    processed_data = load_and_preprocess_data(file_path)

    # 2. 计算每个孕妇的最早达标时间
    individual_results = calculate_reach_time(processed_data)

    # 3. 执行辛普森相关性分析
    correlation_results = simpson_correlation_analysis(individual_results)
    print("\n相关性分析结果:")
    print(correlation_results)

    # 4. 执行分层分析（检测辛普森悖论）
    # 按年龄分层
    age_stratified_results = perform_stratified_analysis(
        individual_results, "年龄", strata_count=4
    )
    print("\n按年龄分层的辛普森分析结果:")
    print(age_stratified_results)

    # 5. 执行多元回归分析
    regression_results = multivariate_regression_analysis(individual_results)

    # 6. 分析检测误差对结果的影响
    error_impact_results = analyze_detection_error_impact(processed_data)
    print("\n检测误差影响分析结果:")
    print(error_impact_results)

    # 7. 可视化结果
    visualize_correlation_results(
        correlation_results, individual_results, regression_results
    )
    visualize_simpson_results(age_stratified_results)
    visualize_error_impact(error_impact_results)

    # 8. 保存结果
    save_results(
        processed_data,
        individual_results,
        correlation_results,
        age_stratified_results,
        regression_results,
        error_impact_results,
    )

    print("\n=== 分析完成 ===")
    # 返回所有结果以便调用者使用
    return {
        "processed_data": processed_data,
        "individual_results": individual_results,
        "correlation_results": correlation_results,
        "simpson_results": age_stratified_results,
        "regression_results": regression_results,
        "error_impact_results": error_impact_results,
    }


if __name__ == "__main__":
    main()
