from pandas import read_excel, DataFrame
from datetime import datetime, timedelta
from matplotlib import pyplot as plt
from sklearn.linear_model import LinearRegression
import numpy as np
import statsmodels.api as sm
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


# 数据预处理
processed_data = preprocess_data(data)
# 设定达标浓度阈值
threshold = 0.04


# 多元回归模型系数（来自t1结果）
def predict_y_concentration(bmi, week):
    return (
        -0.197869
        + -0.002149 * bmi
        + 0.060205 * week
        + -0.003460 * (week**2)
        + 0.000065 * (week**3)
    )


# 计算每个孕妇首次达标孕周
def get_first_reach_week(row, min_week=8, max_week=24, step=0.1):
    bmi = row["孕妇BMI"]
    for week in np.arange(min_week, max_week, step):
        y = predict_y_concentration(bmi, week)
        if y >= threshold:
            return week
    return None  # 未达标


processed_data["首次达标孕周"] = [
    get_first_reach_week(row) for _, row in processed_data.iterrows()
]

# 按照首次达标孕周进行分组
group_results = (
    processed_data.groupby("孕妇代码").agg({"首次达标孕周": "min"}).reset_index()
)


# 可选：保存分组结果
group_results.to_excel("最早达标时间.xlsx", index=False)
print("\n分组最早达标孕周已保存为'最早达标时间.xlsx'")
