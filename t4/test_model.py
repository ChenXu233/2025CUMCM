import pandas as pd
import numpy as np
import joblib
import os


# 测试模型加载和预测功能
def test_model():
    """测试模型的加载和预测功能"""
    try:
        # 检查模型文件是否存在
        model_path = "fetal_anomaly_model.pkl"
        if os.path.exists(model_path):
            print(f"加载模型: {model_path}")
            model_data = joblib.load(model_path)
            model = model_data["model"]
            selected_features = model_data["selected_features"]

            print(f"模型加载成功，使用的特征: {selected_features}")

            # 创建一个示例数据用于预测测试
            # 注意：这里只是模拟数据，实际应用中需要使用真实的输入数据
            sample_data = {
                "孕妇BMI": [25.5, 30.2],
                "原始读段数": [6000000, 5500000],
                "在参考基因组上比对的比例": [0.8, 0.78],
                "重复读段的比例": [0.03, 0.04],
                "唯一比对的读段数": [4800000, 4300000],
                "GC含量": [0.4, 0.41],
                "13号染色体的Z值": [0.5, -1.2],
                "18号染色体的Z值": [-0.2, 1.5],
                "21号染色体的Z值": [0.8, -0.9],
                "X染色体的Z值": [1.2, 0.8],
            }

            # 确保所有需要的特征都有值
            for feature in selected_features:
                if feature not in sample_data:
                    # 为缺失的特征添加默认值
                    if "比率" in feature or "比例" in feature:
                        sample_data[feature] = [0.5, 0.5]  # 比例类特征默认值
                    elif "指数" in feature:
                        sample_data[feature] = [1.0, 1.0]  # 指数类特征默认值
                    elif "分类" in feature:
                        sample_data[feature] = [1, 1]  # 分类特征默认值
                    else:
                        sample_data[feature] = [0, 0]  # 其他特征默认值

            # 创建DataFrame
            sample_df = pd.DataFrame(sample_data)

            # 只选择模型需要的特征
            sample_df = sample_df[selected_features]

            # 进行预测
            predictions = model.predict(sample_df)
            probabilities = model.predict_proba(sample_df)

            print("\n预测结果:")
            for i in range(len(predictions)):
                result = "健康" if predictions[i] == 1 else "异常"
                print(
                    f"样本 {i + 1}: 预测为{result}，概率为{probabilities[i][predictions[i]]:.4f}"
                )
        else:
            print(f"模型文件 {model_path} 不存在，请先运行t4.py训练模型。")
            print("\n你可以使用以下命令训练模型：")
            print("python t4.py")
    except Exception as e:
        print(f"测试过程中出现错误: {e}")


# 检查数据文件是否存在
def check_data_file():
    """检查数据文件是否存在"""
    data_path = "e:/work/数模/2025CUMCM/data/附件.xlsx"
    if os.path.exists(data_path):
        print(f"数据文件存在: {data_path}")
        try:
            # 读取一小部分数据来验证格式
            df = pd.read_excel(data_path, nrows=5)
            print(f"\n数据文件格式正确，包含以下列:")
            print(df.columns.tolist())
            return True
        except Exception as e:
            print(f"数据文件格式错误: {e}")
            return False
    else:
        print(f"数据文件不存在: {data_path}")
        return False


# 显示使用说明
def show_usage():
    """显示使用说明"""
    usage = """
    =========================================================
                     女胎异常判定模型使用说明
    =========================================================
    
    1. 训练模型:
       运行主程序t4.py进行模型训练
       命令: python t4.py
       
    2. 模型功能:
       - 加载Excel数据文件
       - 预处理数据并进行特征工程
       - 训练随机森林分类器
       - 生成模型评估报告和可视化图表
       - 保存训练好的模型
    
    3. 输出结果:
       - confusion_matrix.png: 混淆矩阵可视化
       - roc_curve.png: ROC曲线可视化
       - feature_importance.png: 特征重要性排序
       - fetal_anomaly_model.pkl: 训练好的模型文件
    
    4. 模型应用:
       - 加载保存的模型进行新样本预测
       - 根据特征重要性理解影响女胎异常的关键因素
       - 调整阈值平衡灵敏度和特异度
    
    注意: 确保data目录下有正确格式的附件.xlsx数据文件
    =========================================================
    """
    print(usage)


if __name__ == "__main__":
    # 显示使用说明
    show_usage()

    # 检查数据文件
    print("\n检查数据文件...")
    data_exists = check_data_file()

    # 测试模型
    print("\n测试模型功能...")
    test_model()
