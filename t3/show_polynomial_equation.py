import numpy as np
import pandas as pd
import sympy as sp
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from model import load_and_preprocess_data, compare_bmi_height_weight_models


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
                        term *= sym ** int(power)
                    else:
                        term *= sym
                    break
        equation += coefficient * term

    # 简化表达式并转换为字符串
    simplified_equation = sp.simplify(equation)

    return f"Y染色体浓度 = {simplified_equation}"


def main(file_path="./data/附件.xlsx", polynomial_degree=3):
    """
    主函数，加载数据、训练模型并输出多项式拟合的数学表达式

    参数:
    file_path: 数据文件路径
    polynomial_degree: 多项式回归的次数
    """
    print("=== 提取多项式拟合模型的数学表达式 ===")

    try:
        # 1. 加载和预处理数据
        print("加载和预处理数据中...")
        processed_data = load_and_preprocess_data(file_path)

        # 2. 训练多项式回归模型
        print(f"训练{polynomial_degree}次多项式回归模型中...")
        model_comparison_results = compare_bmi_height_weight_models(
            processed_data, degree=polynomial_degree
        )

        if model_comparison_results is not None:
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

            print("\n=== 提取完成 ===")

            # 保存数学表达式到文件
            with open("polynomial_equations.txt", "w", encoding="utf-8") as f:
                f.write(f"=== 多项式模型数学表达式 ===\n\n")
                f.write(f"BMI模型 ({degree}次多项式):\n")
                f.write(f"{bmi_equation}\n\n")
                f.write(f"身高体重模型 ({degree}次多项式):\n")
                f.write(f"{height_weight_equation}\n")
            print("数学表达式已保存到 polynomial_equations.txt 文件中")
        else:
            print("\n模型训练失败，无法提取数学表达式")

    except FileNotFoundError:
        print(f"错误: 找不到数据文件 '{file_path}'")
        print("请确保数据文件路径正确")
    except Exception as e:
        print(f"执行过程中发生错误: {str(e)}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    # 运行主函数
    # 可以修改多项式次数参数来查看不同次数的多项式表达式
    main(polynomial_degree=3)
