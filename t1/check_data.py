from pandas import read_excel

try:
    # 读取数据文件
    data = read_excel("../data/附件.xlsx", sheet_name="男胎检测数据")

    # 显示数据的前几行
    print("数据前5行:")
    print(data.head())

    # 显示数据的列名
    print("\n数据列名:")
    print(list(data.columns))

    # 显示数据的基本信息
    print("\n数据基本信息:")
    print(f"数据形状: {data.shape}")
    print(f"数据类型:")
    print(data.dtypes)

    # 显示缺失值情况
    print("\n缺失值情况:")
    print(data.isnull().sum())

    # 显示数值列的统计信息
    print("\n数值列统计信息:")
    print(data.describe())

except Exception as e:
    print(f"读取数据时出错: {e}")
