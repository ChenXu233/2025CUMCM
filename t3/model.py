import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from datetime import datetime, timedelta
import warnings
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_auc_score,
    r2_score,
)
from sklearn.pipeline import Pipeline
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
        # 添加原始数据以便可视化拟合曲线
        "X1": X1,  # BMI特征
        "X2": X2,  # 身高体重特征
        "y": y,  # 目标变量
        "degree": degree,  # 多项式次数
    }

    # 可视化比较结果
    visualize_model_comparison(results)

    return results


def visualize_model_comparison(results):
    """
    可视化BMI模型和身高体重模型的比较结果

    参数:
    results: compare_bmi_height_weight_models函数的返回结果
    """
    print("=== 可视化模型比较结果 ===")

    # 创建画布 - 调整为3行2列布局，增加拟合曲线图表
    plt.figure(figsize=(15, 15))

    # 1. 比较两个模型的R²得分
    plt.subplot(2, 2, 1)
    scores = [
        results["model1"]["train_score"],
        results["model1"]["test_score"],
        results["model2"]["train_score"],
        results["model2"]["test_score"],
    ]
    labels = [
        f"{results['model1']['name']} - 训练",
        f"{results['model1']['name']} - 测试",
        f"{results['model2']['name']} - 训练",
        f"{results['model2']['name']} - 测试",
    ]
    colors = ["blue", "lightblue", "green", "lightgreen"]

    plt.bar(labels, scores, color=colors)
    plt.title("模型R²得分比较")
    plt.ylabel("R²得分")
    plt.xticks(rotation=45, ha="right")
    plt.ylim(0, max(scores) * 1.1)

    # 2. 比较两个模型的MSE和MAE
    plt.subplot(2, 2, 2)

    metrics = ["MSE", "MAE"]
    model1_metrics = [results["model1"]["mse"], results["model1"]["mae"]]
    model2_metrics = [results["model2"]["mse"], results["model2"]["mae"]]

    x = np.arange(len(metrics))
    width = 0.35

    plt.bar(x - width / 2, model1_metrics, width, label=results["model1"]["name"])
    plt.bar(x + width / 2, model2_metrics, width, label=results["model2"]["name"])

    plt.title("模型误差指标比较")
    plt.ylabel("误差值")
    plt.xticks(x, metrics)
    plt.legend()

    # 3. 两个模型预测结果的散点图
    plt.subplot(2, 2, 3)
    plt.scatter(results["y_pred1"], results["y_pred2"], alpha=0.5)

    # 添加对角线，表示预测完全一致
    min_val = min(min(results["y_pred1"]), min(results["y_pred2"]))
    max_val = max(max(results["y_pred1"]), max(results["y_pred2"]))
    plt.plot([min_val, max_val], [min_val, max_val], "r--")

    plt.title(f"两个模型预测结果比较\n相关性: {results['prediction_correlation']:.4f}")
    plt.xlabel(f"{results['model1']['name']} 预测值")
    plt.ylabel(f"{results['model2']['name']} 预测值")

    # 4. 两个模型预测值与实际值的比较
    plt.subplot(3, 2, 4)

    # 排序以便更清晰地观察趋势
    sorted_indices = np.argsort(results["y_test"])
    y_test_sorted = (
        results["y_test"].iloc[sorted_indices]
        if isinstance(results["y_test"], pd.Series)
        else results["y_test"][sorted_indices]
    )
    y_pred1_sorted = results["y_pred1"][sorted_indices]
    y_pred2_sorted = results["y_pred2"][sorted_indices]

    plt.scatter(
        range(len(y_test_sorted)),
        y_test_sorted,
        color="black",
        alpha=0.5,
        label="实际值",
    )
    plt.scatter(
        range(len(y_test_sorted)),
        y_pred1_sorted,
        color="blue",
        alpha=0.3,
        label=f"{results['model1']['name']} 预测",
    )
    plt.scatter(
        range(len(y_test_sorted)),
        y_pred2_sorted,
        color="green",
        alpha=0.3,
        label=f"{results['model2']['name']} 预测",
    )

    plt.title("预测值与实际值比较")
    plt.ylabel("Y染色体浓度")
    plt.xlabel("样本索引")
    plt.legend()

    # 5. BMI模型的多项式拟合曲线
    plt.subplot(3, 2, 5)

    # 准备数据用于绘制拟合曲线
    X1 = results["X1"].values
    y = results["y"].values
    model1 = results["model1"]["model"]
    degree = results["degree"]

    # 排序以获得平滑的曲线
    sorted_indices = np.argsort(X1[:, 0])
    X1_sorted = X1[sorted_indices]

    # 使用模型进行预测
    y_pred1_smooth = model1.predict(X1_sorted)

    # 绘制散点图和拟合曲线
    plt.scatter(X1[:, 0], y, alpha=0.5, color="blue", label="实际数据")
    plt.plot(
        X1_sorted[:, 0],
        y_pred1_smooth,
        color="red",
        linewidth=2,
        label=f"{degree}次多项式拟合曲线",
    )
    plt.title(f"BMI与Y染色体浓度的{degree}次多项式拟合")
    plt.xlabel("BMI")
    plt.ylabel("Y染色体浓度")
    plt.legend()

    # 6. 身高与Y染色体浓度的关系(单独展示身高的影响)
    plt.subplot(3, 2, 6)

    # 提取身高数据并预测
    height_data = results["X2"][["身高"]].values
    sorted_height_indices = np.argsort(height_data[:, 0])
    height_sorted = height_data[sorted_height_indices]

    # 为了简化可视化，这里使用平均体重作为固定值来预测
    avg_weight = results["X2"]["体重"].mean()
    height_weight_pred_data = np.column_stack(
        (height_sorted[:, 0], np.full_like(height_sorted[:, 0], avg_weight))
    )

    # 使用模型2进行预测
    y_pred_height = results["model2"]["model"].predict(height_weight_pred_data)

    # 绘制散点图和拟合曲线
    plt.scatter(results["X2"]["身高"], y, alpha=0.5, color="green", label="实际数据")
    plt.plot(
        height_sorted[:, 0],
        y_pred_height,
        color="purple",
        linewidth=2,
        label=f"{degree}次多项式拟合曲线(体重固定为平均值)",
    )
    plt.title(f"身高与Y染色体浓度的{degree}次多项式拟合")
    plt.xlabel("身高")
    plt.ylabel("Y染色体浓度")
    plt.legend()

    plt.tight_layout()
    plt.savefig("model_comparison.png", dpi=300, bbox_inches="tight")
    plt.show()


# 主函数示例，展示如何使用新添加的功能
def main_example(file_path="./data/附件.xlsx"):
    """
    主函数示例，展示如何使用模型比较功能

    参数:
    file_path: 数据文件路径
    polynomial_degree: 多项式回归的次数，默认为2
    """
    print("=== 模型比较功能示例 ===")

    try:
        # 1. 加载和预处理数据
        processed_data = load_and_preprocess_data(file_path)

        # 2. 比较BMI模型和身高体重模型
        model_comparison_results = compare_bmi_height_weight_models(processed_data)

        if model_comparison_results is not None:
            # 3. 计算每个孕妇的最早达标时间（原有功能）
            individual_results = calculate_reach_time(processed_data)

            # 可以根据需要添加其他分析
            print("\n=== 分析完成 ===")
        else:
            print("\n模型比较失败")

    except Exception as e:
        print(f"执行过程中发生错误: {str(e)}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    # 运行主函数示例
    # 可以通过修改polynomial_degree参数来调整多项式次数
    main_example()  # 默认使用2次多项式，可根据需要调整
