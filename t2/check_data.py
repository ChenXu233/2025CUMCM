import pandas as pd

try:
    # 读取数据文件
    data = pd.read_excel("../data/附件.xlsx", sheet_name="男胎检测数据")

    # 查看数据的基本信息
    print("数据形状:", data.shape)
    print("\n数据列名:", data.columns.tolist())
    print("\n前5行数据:")
    print(data.head())

    # 查看每个孕妇的检测次数
    pregnant_counts = data["孕妇代码"].value_counts()
    print("\n每个孕妇的检测次数统计:")
    print(pregnant_counts.describe())
    print("\n检测次数最多的10个孕妇:")
    print(pregnant_counts.head(10))

    # 查看Y染色体浓度的分布
    print("\nY染色体浓度的统计描述:")
    print(data["Y染色体浓度"].describe())

    # 查看BMI的分布
    print("\n孕妇BMI的统计描述:")
    print(data["孕妇BMI"].describe())
except Exception as e:
    print(f"读取文件出错: {e}")
