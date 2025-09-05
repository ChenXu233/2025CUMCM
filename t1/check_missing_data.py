from pandas import read_excel

# 读取数据
data = read_excel("../data/附件.xlsx", sheet_name="男胎检测数据")

# 查看所有列名
print("数据列名:")
print(list(data.columns))

# 检查是否有"末次月经时间"列
if "末次月经时间" in data.columns:
    # 查看"末次月经时间"列的缺失情况
    missing_count = data["末次月经时间"].isnull().sum()
    total_count = len(data)
    missing_percentage = (missing_count / total_count) * 100

    print(f"\n末次月经时间缺失情况:")
    print(f"总记录数: {total_count}")
    print(f"缺失记录数: {missing_count}")
    print(f"缺失比例: {missing_percentage:.2f}%")

    # 查看"检测时间"列是否存在及类型
    if "检测时间" in data.columns:
        print(f"\n检测时间列类型: {data['检测时间'].dtype}")
        print("检测时间样例:")
        print(data["检测时间"].head(5))
    else:
        print("\n未找到'检测时间'列")

    # 查看"检测孕周"列
    if "检测孕周" in data.columns:
        print(f"\n检测孕周列类型: {data['检测孕周'].dtype}")
        print("检测孕周样例:")
        print(data["检测孕周"].head(5))
else:
    print("\n未找到'末次月经时间'列")
    # 列出所有日期时间相关的列
    print("\n所有列及其类型:")
    for col in data.columns:
        print(f"{col}: {data[col].dtype}")
