import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import warnings
from scipy.optimize import minimize
from scipy import stats
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from scipy.stats import pearsonr, spearmanr
from sklearn.pipeline import Pipeline
import sympy as sp

warnings.filterwarnings("ignore")
# 设置中文显示
plt.rcParams["font.sans-serif"] = ["SimHei", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False

# 全局设置
default_threshold = 0.04
quantile = 0.05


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


def load_and_preprocess_data1(file_path):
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


def calculate_reach_time1(processed_data):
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


def compare_bmi_height_weight_models(processed_data, degree=3):
    """
    比较BMI模型和身高体重模型对Y染色体浓度的预测能力是否一致
    使用多项式回归模型（包含高次项）

    参数:
    processed_data: 预处理后的数据
    degree: 多项式的次数，默认为2（平方项）

    返回:
    包含两个模型性能比较的结果字典
    """
    print(f"=== 比较BMI模型和身高体重模型 (多项式次数: {degree}) ===")

    # 准备数据
    # 过滤掉Y染色体浓度不在有效范围内的记录
    valid_data = processed_data[
        (processed_data["Y染色体浓度"] > 0) & (processed_data["Y染色体浓度"] < 1)
    ].copy()

    # 检查是否有足够的数据
    if len(valid_data) < 10:
        print("警告: 有效数据量不足，无法进行模型比较")
        return None

    # 选择特征和目标变量
    # 检查列名并选择正确的列
    if "孕妇BMI" in valid_data.columns:
        # 模型1: 使用BMI作为特征
        X1 = valid_data[["孕妇BMI"]]
    else:
        print("错误: 数据中找不到'孕妇BMI'列")
        return None

    # 检查身高和体重列是否存在
    if "身高" not in valid_data.columns or "体重" not in valid_data.columns:
        print("错误: 数据中找不到'身高'或'体重'列")
        return None

    # 模型2: 使用身高和体重作为特征
    X2 = valid_data[["身高", "体重"]]

    # 目标变量
    y = valid_data["Y染色体浓度"]

    # 分割训练集和验证集
    # 使用相同的随机状态确保两个模型在相同的数据分割上进行比较
    X1_train, X1_test, y_train, y_test = train_test_split(
        X1, y, test_size=0.3, random_state=42
    )

    # 为第二个模型获取相同的数据分割
    # 使用相同的索引来确保分割一致
    X2_train = X2.loc[X1_train.index]
    X2_test = X2.loc[X1_test.index]

    # 创建多项式回归模型1: BMI多项式模型
    # 使用Pipeline组合多项式特征转换和线性回归
    model1 = Pipeline(
        [
            ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
            ("linear", LinearRegression()),
        ]
    )
    model1.fit(X1_train, y_train)

    # 创建多项式回归模型2: 身高体重多项式模型
    model2 = Pipeline(
        [
            ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
            ("linear", LinearRegression()),
        ]
    )
    model2.fit(X2_train, y_train)

    # 在验证集上评估模型
    model1_train_score = model1.score(X1_train, y_train)
    model1_test_score = model1.score(X1_test, y_test)

    model2_train_score = model2.score(X2_train, y_train)
    model2_test_score = model2.score(X2_test, y_test)

    # 计算预测结果
    y_pred1 = model1.predict(X1_test)
    y_pred2 = model2.predict(X2_test)

    # 计算两个模型预测结果的相关性
    pred_correlation, pred_p_value = pearsonr(y_pred1, y_pred2)

    # 计算均方误差
    mse1 = np.mean((y_test - y_pred1) ** 2)
    mse2 = np.mean((y_test - y_pred2) ** 2)

    # 计算平均绝对误差
    mae1 = np.mean(np.abs(y_test - y_pred1))
    mae2 = np.mean(np.abs(y_test - y_pred2))

    # 输出结果
    print(
        f"模型1 (BMI) - 训练R²: {model1_train_score:.4f}, 测试R²: {model1_test_score:.4f}"
    )
    print(
        f"模型2 (身高体重) - 训练R²: {model2_train_score:.4f}, 测试R²: {model2_test_score:.4f}"
    )
    print(
        f"两个模型预测结果的相关性: {pred_correlation:.4f} (p-value: {pred_p_value:.4f})"
    )
    print(f"模型1 MSE: {mse1:.6f}, 模型2 MSE: {mse2:.6f}")
    print(f"模型1 MAE: {mae1:.6f}, 模型2 MAE: {mae2:.6f}")

    # 判断两个模型是否一致
    # 可以通过比较R²差异、预测结果相关性等指标
    # 这里我们设定一些简单的阈值来判断
    r2_diff = abs(model1_test_score - model2_test_score)
    # 如果R²差异小于0.05，则认为两个模型一致
    is_consistent = r2_diff < 0.05

    print(f"两个模型是否一致: {'是' if is_consistent else '否'}")

    # 返回结果
    results = {
        "model1": {
            "name": "BMI模型",
            "train_score": model1_train_score,
            "test_score": model1_test_score,
            "mse": mse1,
            "mae": mae1,
            "model": model1,
        },
        "model2": {
            "name": "身高体重模型",
            "train_score": model2_train_score,
            "test_score": model2_test_score,
            "mse": mse2,
            "mae": mae2,
            "model": model2,
        },
        "prediction_correlation": pred_correlation,
        "prediction_p_value": pred_p_value,
        "r2_difference": r2_diff,
        "is_consistent": is_consistent,
        "y_test": y_test,
        "y_pred1": y_pred1,
        "y_pred2": y_pred2,
        "X1": X1,  # BMI特征
        "X2": X2,  # 身高体重特征
        "y": y,  # 目标变量
        "degree": degree,  # 多项式次数
    }

    return results


def extract_polynomial_equation(model, feature_names, degree):
    """
    提取多项式回归模型的数学表达式

    参数:
    model: 训练好的多项式回归模型Pipeline
    feature_names: 特征名称列表
    degree: 多项式次数

    返回:
    数学表达式字符串
    """
    # 获取PolynomialFeatures和LinearRegression步骤
    poly = model.named_steps["poly"]
    linear = model.named_steps["linear"]

    # 获取多项式特征的名称
    poly_feature_names = poly.get_feature_names_out(feature_names)

    # 获取回归系数
    coef = linear.coef_
    intercept = linear.intercept_

    # 创建符号变量
    symbols = {name: sp.Symbol(name) for name in feature_names}

    # 构建多项式表达式
    equation = sp.sympify(intercept)

    for i, (feature_name, coefficient) in enumerate(zip(poly_feature_names, coef)):
        # 处理特征名中的^和空格
        term = 1
        parts = feature_name.split()
        for part in parts:
            for name, sym in symbols.items():
                if name in part:
                    if "^" in part:
                        var, power = part.split("^")
                        term *= sym ** int(power)  # type: ignore
                    else:
                        term *= sym  # type: ignore
                    break
        equation += coefficient * term

    # 简化表达式并转换为字符串
    simplified_equation = sp.simplify(equation)

    return f"Y染色体浓度 = {simplified_equation}"


def simpson_correlation_analysis1(individual_results):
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


def perform_stratified_analysis1(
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


def multivariate_regression_analysis1(individual_results):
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


def analyze_detection_error_impact1(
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


def visualize_correlation_results1(
    factor_correlations, individual_results, regression_results=None
):
    """可视化相关性分析结果"""
    print("=== 可视化相关性分析结果 ===")

    # 创建画布
    plt.figure(figsize=(14, 7))

    # 1. 所有因素之间的相关性矩阵热图 (n*n方格形式)
    plt.subplot(1, 2, 1)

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

    # 2. 特征重要性条形图
    if regression_results is not None:
        plt.subplot(1, 2, 2)
        importance = regression_results["feature_importance"]
        sns.barplot(x="系数", y="特征", data=importance, palette="viridis")
        plt.title("多元回归模型中的特征重要性")
        plt.xlabel("回归系数")

    plt.tight_layout()
    plt.savefig("correlation_analysis.png", dpi=300, bbox_inches="tight")
    plt.show()


def visualize_simpson_results1(simpson_results):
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


def visualize_error_impact1(error_impact_results_df):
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


def save_results1(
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
        h = group_data["达标时间"].quantile(quantile)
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
            time_5th_percentile = group_data["达标时间"].quantile(quantile)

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


def loss(b, individual_results, time_weight=0.99, quantile=quantile):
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
    processed_data,
    individual_results,
    optimized_b,
    threshold=default_threshold,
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
        original_5th_quantile = individual_results["达标时间"].quantile(quantile)
        error_5th_quantile = error_individual_results_df["达标时间"].quantile(quantile)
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
                    original_group_5th = original_group["达标时间"].quantile(quantile)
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
            - stats.t.ppf(0.9, len(error_individual_results_df) - 1) * error_std
        )
        upper_bound = (
            error_mean
            + stats.t.ppf(0.95, len(error_individual_results_df) - 1) * error_std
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
        if len(merged_results) > 0:
            diff_mean = merged_results["time_diff"].mean()
            diff_std = merged_results["time_diff"].std()
            diff_lower = (
                diff_mean - stats.t.ppf(0.975, len(merged_results) - 1) * diff_std
            )
            diff_upper = (
                diff_mean + stats.t.ppf(0.975, len(merged_results) - 1) * diff_std
            )
            print(
                f"误差导致的达标时间差异95%置信区间: [{diff_lower:.3f}, {diff_upper:.3f}]周"
            )

    print("\n=== 误差分析完成 ===")

    print("=== 总体95%置信区间分析结果 ===")
    print("95%置信区间定义：基于t分布的误差后数据平均值的置信区间")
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


# 为每个孕妇可视化预测模型数据
def visualize_individual_predictions(processed_data):
    """为每个孕妇的预测模型绘制数据图表，显示预测的孕周和Y染色体浓度的关系，使用默认BMI分组"""

    # 首先，获取每个孕妇的平均BMI和达标时间
    individual_results = get_individual_reach_time(processed_data)

    # 使用默认分组方式对BMI进行分组
    bmi_groups, group_stats = group_by_bmi(individual_results)

    # 获取分组数据
    groups = []
    for group_id in sorted(bmi_groups["BMI分组"].unique()):
        group_data = bmi_groups[bmi_groups["BMI分组"] == group_id]
        # 根据group_id获取对应的BMI范围标签
        if group_id == 0:
            group_name = "BMI [20,28)"
        elif group_id == 1:
            group_name = "BMI [28,32)"
        elif group_id == 2:
            group_name = "BMI [32,36)"
        elif group_id == 3:
            group_name = "BMI [36,40)"
        else:
            group_name = "BMI ≥40"
        groups.append((group_name, group_data))

    group_count = len(groups)

    colors = plt.cm.get_cmap("rainbow")(np.linspace(0, 1, group_count))

    plt.figure(figsize=(16, 12))

    x_smooth = None
    # 为每个分组绘制数据
    for idx, (group_name, group_data) in enumerate(groups):
        # 提取该分组中的孕妇代码
        pregnant_woman_codes = group_data.index

        # 获取这些孕妇的原始数据
        group_raw_data = processed_data[
            processed_data["孕妇代码"].isin(pregnant_woman_codes)
        ]

        # 为该分组中的每个孕妇绘制预测模型数据
        if len(group_raw_data) > 0:
            # 按孕妇代码分组
            for woman_code in pregnant_woman_codes:
                woman_data = group_raw_data[group_raw_data["孕妇代码"] == woman_code]
                if len(woman_data) > 0:
                    # 为每个孕妇绘制淡色的Y染色体浓度随孕周变化的数据
                    plt.scatter(
                        woman_data["检测孕周"],
                        woman_data["Y染色体浓度"],
                        color=colors[idx],
                        alpha=0.15,  # 设置透明度为0.15，使个体数据较淡
                        s=15,
                        marker="o",
                    )

        # 绘制该分组的综合数据（趋势曲线）
        if len(group_raw_data) > 3:
            # 对每个分组的数据进行多项式拟合，展示Y染色体浓度随孕周变化的趋势
            # 提取x和y
            x = group_raw_data["检测孕周"].values
            y = group_raw_data["Y染色体浓度"].values

            if len(x) > 2 and len(y) > 2:
                try:
                    # 3次多项式拟合
                    z = np.polyfit(x, y, 3)
                    p = np.poly1d(z)

                    # 生成更密集的x值用于绘制平滑曲线
                    x_smooth = np.linspace(min(x), max(x) + 2, 100)

                    # 绘制分组综合趋势曲线
                    plt.plot(
                        x_smooth,
                        p(x_smooth),
                        color=colors[idx],
                        linewidth=3,
                        label=f"{group_name} - 分组综合趋势",
                    )

                    # 绘制该分组的达标阈值线
                    plt.axhline(
                        y=default_threshold,
                        color=colors[idx],
                        linestyle="--",
                        alpha=0.7,
                    )
                except Exception as e:
                    print(f"拟合分组 {group_name} 的曲线时出错: {e}")

    # 添加达标阈值的全局标签
    plt.axhline(y=default_threshold, color="black", linestyle="--", alpha=0.5)
    if x_smooth is not None:
        plt.text(
            max(x_smooth) - 1,
            default_threshold + 0.002,
            f"达标阈值: {default_threshold}",
            horizontalalignment="right",
            verticalalignment="bottom",
        )
    else:
        raise

    plt.xlabel("孕周")
    plt.ylabel("Y染色体浓度")
    plt.title("所有孕妇个体及分组综合预测模型数据（孕周与Y染色体浓度的关系）")
    plt.legend(loc="best", bbox_to_anchor=(1.05, 1), borderaxespad=0.0)
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.tight_layout(rect=(0, 0, 0.9, 1))
    plt.savefig("individual_predictions_function.png", dpi=300, bbox_inches="tight")
    plt.show()

    # 创建箱线图，展示各BMI分组的预测达标时间分布
    plt.figure(figsize=(12, 8))

    # 为每个分组创建箱线图数据
    box_data = []
    box_labels = []
    box_colors = []

    for idx, (group_name, group_data) in enumerate(groups):
        if len(group_data) > 0:
            box_data.append(group_data["达标时间"])
            box_labels.append(group_name)
            box_colors.append(colors[idx])

    if box_data:
        boxplot = plt.boxplot(
            box_data, tick_labels=box_labels, patch_artist=True, sym="o"
        )

        # 设置每个箱线图的颜色
        for patch, color in zip(boxplot["boxes"], box_colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)

        # 设置中位数线的颜色
        for median in boxplot["medians"]:
            median.set_color("black")

        plt.xticks(rotation=45, ha="right")
        plt.xlabel("BMI分组")
        plt.ylabel("预测达标时间（周）")
        plt.title("各BMI分组的预测达标时间分布")
        plt.grid(axis="y", linestyle="--", alpha=0.7)
        plt.tight_layout()
        plt.savefig("grouped_predictions_boxplot.png", dpi=300, bbox_inches="tight")
        plt.show()
    else:
        print("没有足够的数据生成箱线图")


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
def main(
    file_path="./data/附件.xlsx",
    threshold=default_threshold,
):
    # 执行分析流程
    print("=== 数据预处理阶段 ===")
    # 1. 数据处理
    processed_data = load_and_preprocess_data(file_path)

    print("\n=== 分析相关性 ===")

    individual_results = calculate_reach_time1(processed_data)

    # 2 .对比身高体重对Y染色体浓度影响模型和BMI模型的差异，并提取数学表达式

    model_comparison_results = compare_bmi_height_weight_models(processed_data)
    if model_comparison_results:
        print("\n=== 多项式模型数学表达式 ===")

        # 提取BMI模型的数学表达式
        model1 = model_comparison_results["model1"]["model"]
        degree = model_comparison_results["degree"]
        bmi_equation = extract_polynomial_equation(model1, ["孕妇BMI"], degree)
        print(f"\nBMI模型 ({degree}次多项式):")
        print(bmi_equation)

        # 提取身高体重模型的数学表达式
        model2 = model_comparison_results["model2"]["model"]
        height_weight_equation = extract_polynomial_equation(
            model2, ["身高", "体重"], degree
        )
        print(f"\n身高体重模型 ({degree}次多项式):")
        print(height_weight_equation)

    # 3. 执行辛普森相关性分析
    correlation_results = simpson_correlation_analysis1(individual_results)
    print("\n相关性分析结果:")
    print(correlation_results)

    # 4. 执行分层分析（检测辛普森悖论）
    # 按年龄分层
    age_stratified_results = perform_stratified_analysis1(
        individual_results, "年龄", strata_count=4
    )
    print("\n按年龄分层的辛普森分析结果:")
    print(age_stratified_results)

    print("\n=== 分析完成 ===")

    # 5. 执行多元回归分析
    regression_results = multivariate_regression_analysis1(individual_results)

    # 6. 分析检测误差对结果的影响
    error_impact_results = analyze_detection_error_impact1(processed_data)
    print("\n检测误差影响分析结果:")
    print(error_impact_results)

    # 7. 可视化结果
    visualize_correlation_results1(
        correlation_results, individual_results, regression_results
    )
    visualize_simpson_results1(age_stratified_results)
    visualize_error_impact1(error_impact_results)

    # 8. 保存结果
    save_results1(
        processed_data,
        individual_results,
        correlation_results,
        age_stratified_results,
        regression_results,
        error_impact_results,
    )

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

    print("\n=== 可视化每个孕妇的预测模型数据 ===")
    visualize_individual_predictions(processed_data)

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
