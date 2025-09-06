import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from mpl_toolkits.mplot3d import Axes3D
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
            # 计算达标比例
            reach_ratio = len(qualified) / len(group)
        else:
            earliest_reach_time = np.nan
            reach_ratio = 0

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
                "达标比例": reach_ratio,
                "检测次数": len(group),
            }
        )

    individual_results = pd.DataFrame(results)
    print(f"计算出个体结果的孕妇数量: {len(individual_results)}")
    return individual_results


def main(file_path):
    """主函数，加载数据、处理数据并生成三维可视化图表"""
    # 加载并预处理数据
    processed_data = load_and_preprocess_data(file_path)

    # 计算每个孕妇的最早达标时间等指标
    individual_results = calculate_reach_time(processed_data)

    # 生成三维可视化图表
    fig, ax = visualize_height_weight_time_3d(individual_results)

    return processed_data, individual_results, fig, ax


def visualize_height_weight_time_3d(individual_results):
    """可视化身高、体重与最早达标时间的三维关系，使用BMI作为颜色映射"""
    print("=== 生成三维可视化图表 ===")

    # 过滤掉无效数据
    valid_data = individual_results.dropna(
        subset=["身高", "体重", "最早达标时间", "BMI"]
    )
    print(f"有效数据点数量: {len(valid_data)}")

    # 创建三维图形
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection="3d")

    # 提取数据
    x = valid_data["身高"].values  # 身高
    y = valid_data["体重"].values  # 体重
    z = valid_data["最早达标时间"].values  # 最早达标时间
    c = valid_data["BMI"].values  # BMI作为颜色映射

    # 创建三维散点图，使用BMI作为颜色
    scatter = ax.scatter(
        x, y, z, c=c, cmap="viridis", s=50, alpha=0.7, edgecolors="w", linewidths=0.5
    )

    # 添加颜色条并设置标签
    cbar = fig.colorbar(scatter, ax=ax, pad=0.1)
    cbar.set_label("BMI指数", fontsize=12)

    # 设置坐标轴标签
    ax.set_xlabel("身高 (cm)", fontsize=12)
    ax.set_ylabel("体重 (kg)", fontsize=12)
    ax.set_zlabel("最早达标时间 (孕周)", fontsize=12)

    # 设置标题
    ax.set_title(
        "身高、体重与最早达标时间的三维关系图 (BMI作为颜色映射)", fontsize=14, pad=20
    )

    # 设置坐标轴刻度字体大小
    for tick in ax.xaxis.get_major_ticks():
        tick.label1.set_fontsize(10)
    for tick in ax.yaxis.get_major_ticks():
        tick.label1.set_fontsize(10)
    for tick in ax.zaxis.get_major_ticks():
        tick.label1.set_fontsize(10)

    # 添加网格线
    ax.grid(True, linestyle="--", alpha=0.7)

    # 设置视角
    ax.view_init(elev=30, azim=45)

    # 调整布局
    plt.tight_layout()

    # 保存图片
    plt.savefig("height_weight_time_3d_bmi_cmap.png", dpi=300, bbox_inches="tight")
    print("三维图表已保存为: height_weight_time_3d_bmi_cmap.png")

    # 显示图表
    plt.show()

    return fig, ax


if __name__ == "__main__":
    # 使用说明
    print("=== 身高体重与最早达标时间三维可视化工具 ===")
    print("本工具用于生成身高、体重与最早达标时间的三维关系图，使用BMI作为颜色映射")

    processed_data, individual_results, fig, ax = main("./data/附件.xlsx")
    print("三维可视化图表生成成功！")
