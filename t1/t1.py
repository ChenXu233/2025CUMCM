from re import X
from pandas import read_excel, DataFrame
from datetime import datetime, timedelta
from matplotlib import pyplot as plt
from sklearn.linear_model import LinearRegression
import numpy as np
import statsmodels.api as sm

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

    # mean = data["13号染色体的GC含量"].mean()
    # std = data["13号染色体的GC含量"].std()
    # data = data[
    #     (data["13号染色体的GC含量"] >= mean - 3 * std)
    #     & (data["13号染色体的GC含量"] <= mean + 3 * std)
    # ]

    # mean = data["18号染色体的GC含量"].mean()
    # std = data["18号染色体的GC含量"].std()
    # data = data[
    #     (data["18号染色体的GC含量"] >= mean - 3 * std)
    #     & (data["18号染色体的GC含量"] <= mean + 3 * std)
    # ]

    # mean = data["21号染色体的GC含量"].mean()
    # std = data["21号染色体的GC含量"].std()
    # data = data[
    #     (data["21号染色体的GC含量"] >= mean - 3 * std)
    #     & (data["21号染色体的GC含量"] <= mean + 3 * std)
    # ]

    mean = data["GC含量"].mean()
    std = data["GC含量"].std()
    data = data[(data["GC含量"] >= mean - 3 * std) & (data["GC含量"] <= mean + 3 * std)]

    data.drop(data[data["孕妇BMI"] < 20].index, inplace=True)

    return data


# 3D可视化和初步判定
def visualize_3d(X_week, X_bmi, Y):
    # 三维图
    fig1 = plt.figure(figsize=(10, 8))
    ax1 = fig1.add_subplot(111, projection="3d")
    ax1.scatter(X_week, X_bmi, Y, c=X_week, cmap="viridis", alpha=0.6)
    ax1.set_xlabel("孕周")
    ax1.set_ylabel("孕妇BMI")
    ax1.set_zlabel("Y染色体浓度")
    ax1.set_title("三维数据散点图")
    plt.tight_layout()
    plt.savefig("三维数据视图.png")
    plt.close()

    # XY平面投影
    fig2 = plt.figure(figsize=(8, 6))
    ax2 = fig2.add_subplot(111)
    ax2.scatter(X_week, X_bmi, c="red", alpha=0.6)
    ax2.set_xlabel("孕周")
    ax2.set_ylabel("孕妇BMI")
    ax2.set_title("孕妇孕周与BMI散点图")
    ax2.grid(True)
    plt.tight_layout()
    plt.savefig("XY平面投影.png")
    plt.close()

    # XZ平面投影
    fig3 = plt.figure(figsize=(8, 6))
    ax3 = fig3.add_subplot(111)

    # 定义颜色和标签
    colors = ["purple", "orange", "yellow", "green", "red"]
    labels = ["20≤BMI<28", "28≤BMI<32", "32≤BMI<36", "36≤BMI<40", "其他"]
    scatter_plots = []

    # 为每个BMI范围创建一个散点图对象
    for i in range(len(labels)):
        if i == 0:
            mask = (X_bmi >= 20) & (X_bmi < 28)
        elif i == 1:
            mask = (X_bmi >= 28) & (X_bmi < 32)
        elif i == 2:
            mask = (X_bmi >= 32) & (X_bmi < 36)
        elif i == 3:
            mask = (X_bmi >= 36) & (X_bmi < 40)
        else:
            mask = (X_bmi < 20) | (X_bmi >= 40)

        if np.any(mask):
            scatter_plots.append(
                ax3.scatter(
                    X_week[mask], Y[mask], c=colors[i], alpha=0.6, label=labels[i]
                )
            )

    ax3.set_xlabel("孕周")
    ax3.set_ylabel("Y染色体浓度")
    ax3.set_title("孕周与Y染色体浓度散点图")
    ax3.grid(True)
    ax3.legend(title="BMI范围", loc="upper right")
    plt.tight_layout()
    plt.savefig("XZ平面投影.png")
    plt.close()

    # YZ平面投影
    fig4 = plt.figure(figsize=(8, 6))
    ax4 = fig4.add_subplot(111)
    # 定义颜色和标签
    colors = ["purple", "orange", "yellow", "green", "red"]
    labels = [
        "8≤孕周<12",
        "12≤孕周<16",
        "16≤孕周<20",
        "20≤孕周<24",
        "24≤孕周<28",
    ]
    scatter_plots = []

    # 为每个BMI范围创建一个散点图对象
    for i in range(len(labels)):
        if i == 0:  # 8≤孕周<12
            mask = (X_week >= 8) & (X_week < 12)
        elif i == 1:  # 12≤孕周<16
            mask = (X_week >= 12) & (X_week < 16)
        elif i == 2:  # 16≤孕周<20
            mask = (X_week >= 16) & (X_week < 20)
        elif i == 3:  # 20≤孕周<24
            mask = (X_week >= 20) & (X_week < 24)
        else:  # 其他
            mask = (X_week < 8) | (X_week >= 24)

        if np.any(mask):
            scatter_plots.append(
                ax4.scatter(
                    X_bmi[mask], Y[mask], c=colors[i], alpha=0.6, label=labels[i]
                )
            )

    ax4.set_xlabel("孕妇BMI")
    ax4.set_ylabel("Y染色体浓度")
    ax4.set_title("孕妇BMI与Y染色体浓度散点图")
    ax4.grid(True)
    # 添加图例
    ax4.legend(title="BMI范围", loc="upper right")
    plt.tight_layout()
    plt.savefig("YZ平面投影.png")
    plt.close()

    print("3D数据可视化图已分开保存为4个单独的图片")


# 多元回归模型拟合
def perform_regression(X_week, X_bmi, Y):
    # 1. 对BMI进行线性拟合
    # 将X_bmi转换为2D数组
    X_bmi_reshaped = X_bmi.reshape(-1, 1)
    linear_bmi_model = LinearRegression()
    linear_bmi_model.fit(X_bmi_reshaped, Y)
    linear_bmi_r2 = linear_bmi_model.score(X_bmi_reshaped, Y)

    # 2. 对孕周进行三次多项式拟合
    # 创建三次多项式特征
    X_week_poly3 = np.hstack(
        [X_week.reshape(-1, 1), (X_week**2).reshape(-1, 1), (X_week**3).reshape(-1, 1)]
    )
    poly3_week_model = LinearRegression()
    poly3_week_model.fit(X_week_poly3, Y)
    poly3_week_r2 = poly3_week_model.score(X_week_poly3, Y)

    # 3. 创建真正的多元回归模型（同时考虑BMI和孕周的影响）
    # 组合特征：BMI + 孕周一次项 + 孕周二次项 + 孕周三次项
    X_combined = np.hstack(
        [
            X_bmi.reshape(-1, 1),
            X_week.reshape(-1, 1),
            (X_week**2).reshape(-1, 1),
            (X_week**3).reshape(-1, 1),
        ]
    )

    # 拟合多元回归模型
    combined_model = LinearRegression()
    combined_model.fit(X_combined, Y)
    combined_r2 = combined_model.score(X_combined, Y)

    # 输出结果
    print("\n回归模型结果:")
    print(f"BMI线性回归 R² = {linear_bmi_r2:.4f}")
    print(f"孕周三次多项式回归 R² = {poly3_week_r2:.4f}")
    print(f"多元回归模型（BMI + 孕周三次多项式） R² = {combined_r2:.4f}")

    return linear_bmi_model, poly3_week_model, combined_model


# 显著性检验
def significance_test(X_week, X_bmi, Y):
    # 确保X_bmi是一维数组
    if len(X_bmi.shape) > 1 and X_bmi.shape[1] == 1:
        X_bmi_flat = X_bmi.flatten()
    else:
        X_bmi_flat = X_bmi

    # 1. BMI线性回归显著性检验
    X_bmi_with_constant = sm.add_constant(X_bmi_flat)
    bmi_linear_reg = sm.OLS(Y, X_bmi_with_constant).fit()
    print("\n1. BMI线性回归显著性检验结果:")
    print(bmi_linear_reg.summary())
    # F检验结果输出
    print(
        f"BMI线性回归 F检验: F-statistic = {bmi_linear_reg.fvalue:.4f}, p-value = {bmi_linear_reg.f_pvalue:.6f}"
    )

    # 2. 孕周三次多项式回归显著性检验
    # 创建三次多项式特征
    week_poly_features = np.column_stack([X_week, X_week**2, X_week**3])
    week_poly_with_constant = sm.add_constant(week_poly_features)
    week_poly_reg = sm.OLS(Y, week_poly_with_constant).fit()
    print("\n2. 孕周三次多项式回归显著性检验结果:")
    print(week_poly_reg.summary())
    # F检验结果输出
    print(
        f"孕周三次多项式回归 F检验: F-statistic = {week_poly_reg.fvalue:.4f}, p-value = {week_poly_reg.f_pvalue}"
    )

    # 3. 复合模型显著性检验（BMI线性 + 孕周三次多项式）
    combined_features = np.column_stack([X_bmi_flat, X_week, X_week**2, X_week**3])
    combined_with_constant = sm.add_constant(combined_features)
    combined_reg = sm.OLS(Y, combined_with_constant).fit()
    print("\n3. 复合模型（BMI线性 + 孕周三次多项式）显著性检验结果:")
    print(combined_reg.summary())
    # F检验结果输出
    print(
        f"复合模型 F检验: F-statistic = {combined_reg.fvalue:.4f}, p-value = {combined_reg.f_pvalue}"
    )

    # 计算p值
    print("\n系数显著性分析:")
    print(f"BMI线性回归系数p值: {bmi_linear_reg.pvalues[1]:.6f}")
    print(
        f"孕周三次多项式回归系数p值: 常数项={week_poly_reg.pvalues[0]:.6f}, 一次项={week_poly_reg.pvalues[1]:.6f}, 二次项={week_poly_reg.pvalues[2]:.6f}, 三次项={week_poly_reg.pvalues[3]:.6f}"
    )
    print(
        f"复合模型系数p值: 常数项={combined_reg.pvalues[0]:.6f}, BMI系数={combined_reg.pvalues[1]:.6f}, 孕周一次项={combined_reg.pvalues[2]:.6f}, 孕周二次项={combined_reg.pvalues[3]:.6f}, 孕周三次项={combined_reg.pvalues[4]:.6f}"
    )

    # 相关性分析
    print("\n自变量相关性分析:")
    # 计算BMI和孕周的相关性
    if len(X_week.shape) > 1:
        X_week_flat = X_week.flatten()
    else:
        X_week_flat = X_week

    corr_bmi_week = np.corrcoef(X_bmi_flat, X_week_flat)[0, 1]
    print(f"BMI与孕周的相关系数: {corr_bmi_week:.6f}")

    # 计算决定系数R^2
    print("\n模型拟合优度:")
    print(f"BMI线性回归 R^2 = {bmi_linear_reg.rsquared:.6f}")
    print(f"孕周三次多项式回归 R^2 = {week_poly_reg.rsquared:.6f}")
    print(f"复合模型 R^2 = {combined_reg.rsquared:.6f}")


# 可视化回归结果
def visualize_independent_and_combined_fit(
    X_week, X_bmi, Y, linear_bmi_model, poly3_week_model, combined_model
):
    # 创建一个新的图形
    fig = plt.figure(figsize=(18, 12))

    # 生成网格点用于绘制回归曲面
    x_min, x_max = X_week.min() - 1, X_week.max() + 1
    y_min, y_max = X_bmi.min() - 1, X_bmi.max() + 1
    week_grid, bmi_grid = np.meshgrid(
        np.linspace(x_min, x_max, 50), np.linspace(y_min, y_max, 50)
    )

    # BMI线性拟合可视化
    ax1 = fig.add_subplot(221, projection="3d")
    ax1.scatter(X_week, X_bmi, Y, c="blue", alpha=0.3, label="原始数据")

    # 预测BMI线性拟合的值
    zz_bmi_linear = linear_bmi_model.predict(bmi_grid.ravel().reshape(-1, 1)).reshape(
        bmi_grid.shape
    )
    ax1.plot_surface(week_grid, bmi_grid, zz_bmi_linear, alpha=0.5, cmap="viridis")

    ax1.set_xlabel("孕周")
    ax1.set_ylabel("孕妇BMI")
    ax1.set_zlabel("Y染色体浓度")
    ax1.set_title(
        f"BMI线性拟合 (R^2 = {linear_bmi_model.score(X_bmi.reshape(-1, 1), Y):.4f})"
    )

    # 孕周三次多项式拟合可视化
    ax2 = fig.add_subplot(222, projection="3d")
    ax2.scatter(X_week, X_bmi, Y, c="blue", alpha=0.3, label="原始数据")

    # 预测孕周三次多项式拟合的值
    week_grid_poly3 = np.hstack(
        [
            week_grid.ravel().reshape(-1, 1),
            (week_grid.ravel() ** 2).reshape(-1, 1),
            (week_grid.ravel() ** 3).reshape(-1, 1),
        ]
    )
    zz_week_poly3 = poly3_week_model.predict(week_grid_poly3).reshape(week_grid.shape)
    ax2.plot_surface(week_grid, bmi_grid, zz_week_poly3, alpha=0.5, cmap="plasma")

    ax2.set_xlabel("孕周")
    ax2.set_ylabel("孕妇BMI")
    ax2.set_zlabel("Y染色体浓度")

    # 计算三次多项式的R²值
    X_week_poly3 = np.hstack(
        [X_week.reshape(-1, 1), (X_week**2).reshape(-1, 1), (X_week**3).reshape(-1, 1)]
    )
    ax2.set_title(
        f"孕周三次多项式拟合 (R^2 = {poly3_week_model.score(X_week_poly3, Y):.4f})"
    )

    # 多元回归模型可视化
    ax3 = fig.add_subplot(223, projection="3d")
    ax3.scatter(X_week, X_bmi, Y, c="blue", alpha=0.3, label="原始数据")

    # 准备多元回归模型的输入特征
    combined_features_grid = np.column_stack(
        [
            bmi_grid.ravel(),
            week_grid.ravel(),
            week_grid.ravel() ** 2,
            week_grid.ravel() ** 3,
        ]
    )

    # 计算多元回归模型的预测值
    zz_combined = combined_model.predict(combined_features_grid).reshape(
        week_grid.shape
    )

    ax3.plot_surface(week_grid, bmi_grid, zz_combined, alpha=0.5, cmap="inferno")
    ax3.set_xlabel("孕周")
    ax3.set_ylabel("孕妇BMI")
    ax3.set_zlabel("Y染色体浓度")

    # 计算多元回归模型的R²值
    X_combined = np.hstack(
        [
            X_bmi.reshape(-1, 1),
            X_week.reshape(-1, 1),
            (X_week**2).reshape(-1, 1),
            (X_week**3).reshape(-1, 1),
        ]
    )
    ax3.set_title(f"多元回归模型 (R^2 = {combined_model.score(X_combined, Y):.4f})")

    # 残差分析图
    ax4 = fig.add_subplot(224)
    # 计算实际数据的多元回归预测值
    combined_pred = combined_model.predict(X_combined)
    residuals = Y - combined_pred
    ax4.scatter(combined_pred, residuals, alpha=0.6)
    ax4.axhline(y=0, color="r", linestyle="-")
    ax4.set_xlabel("预测值")
    ax4.set_ylabel("残差")
    ax4.set_title("多元回归残差分析")
    ax4.grid(True)

    plt.tight_layout()
    plt.savefig("独立与复合拟合3D可视化.png")
    print("独立与复合拟合3D可视化图已保存为'独立与复合拟合3D可视化.png'")


# 生成各维度的回归曲线图
def plot_individual_regressions(X_week, X_bmi, Y, linear_bmi_model, poly3_week_model):
    # 创建图形
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    # 1. 孕周与Y染色体浓度的关系（控制BMI为平均值）
    ax1 = axes[0]
    bmi_mean = X_bmi.mean()

    x_range = np.linspace(X_week.min(), X_week.max(), 100)

    # 创建三次多项式特征
    week_range_poly3 = np.hstack(
        [
            x_range.reshape(-1, 1),
            (x_range**2).reshape(-1, 1),
            (x_range**3).reshape(-1, 1),
        ]
    )

    # 使用孕周三次多项式模型进行预测
    y_pred_week_poly3 = poly3_week_model.predict(week_range_poly3)

    # 计算原始数据的三次多项式特征用于R²
    X_week_poly3 = np.hstack(
        [X_week.reshape(-1, 1), (X_week**2).reshape(-1, 1), (X_week**3).reshape(-1, 1)]
    )

    # 绘制原始数据散点图（按BMI分组着色）
    ax1.scatter(X_week, Y, c=X_bmi, cmap="viridis", alpha=0.6, label="原始数据")

    ax1.plot(
        x_range,
        y_pred_week_poly3,
        "b-.",
        linewidth=2,
        label=f"三次多项式回归 (R^2 = {poly3_week_model.score(X_week_poly3, Y):.4f})",
    )

    ax1.set_xlabel("孕周")
    ax1.set_ylabel("Y染色体浓度")
    ax1.set_title("孕周与Y染色体浓度的关系")
    ax1.legend()
    ax1.grid(True)

    # 2. BMI与Y染色体浓度的关系
    ax2 = axes[1]
    week_mean = X_week.mean()

    bmi_range = np.linspace(X_bmi.min(), X_bmi.max(), 100).reshape(-1, 1)

    # 使用BMI线性模型进行预测
    y_pred_bmi_linear = linear_bmi_model.predict(bmi_range)

    ax2.scatter(X_bmi, Y, c=X_bmi, cmap="plasma", alpha=0.6, label="原始数据")

    # 绘制回归曲线
    ax2.plot(
        bmi_range,
        y_pred_bmi_linear,
        "r-",
        linewidth=2,
        label=f"线性回归 (R^2 = {linear_bmi_model.score(X_bmi.reshape(-1, 1), Y):.4f})",
    )

    ax2.set_xlabel("BMI")
    ax2.set_ylabel("Y染色体浓度")
    ax2.set_title("BMI与Y染色体浓度的关系")
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig("各维度回归曲线图.png")
    print("各维度回归曲线图已保存为'各维度回归曲线图.png'")


# 输出回归模型的数学表达式
def print_regression_expressions(linear_bmi_model, poly3_week_model, combined_model):
    print("\n回归模型数学表达式:")

    # BMI线性回归表达式
    linear_coef = linear_bmi_model.coef_
    linear_intercept = linear_bmi_model.intercept_
    print("1. BMI线性回归:")
    print(f"Y染色体浓度 = {linear_intercept:.6f} + {linear_coef[0]:.6f}*BMI")

    # 孕周三次多项式回归表达式
    poly3_coef = poly3_week_model.coef_
    poly3_intercept = poly3_week_model.intercept_
    print("\n2. 孕周三次多项式回归:")
    print(
        f"Y染色体浓度 = {poly3_intercept:.6f} + {poly3_coef[0]:.6f}*孕周 + {poly3_coef[1]:.6f}*孕周^2 + {poly3_coef[2]:.6f}*孕周^3"
    )

    # 多元回归模型表达式
    combined_coef = combined_model.coef_
    combined_intercept = combined_model.intercept_
    print("\n3. 多元回归模型 (BMI + 孕周三次多项式):")
    print(
        f"Y染色体浓度 = {combined_intercept:.6f} + {combined_coef[0]:.6f}*BMI + {combined_coef[1]:.6f}*孕周 + {combined_coef[2]:.6f}*孕周^2 + {combined_coef[3]:.6f}*孕周^3"
    )


# 数据预处理
processed_data = preprocess_data(data.copy())

X_week = processed_data["孕周"].values
X_bmi = processed_data["孕妇BMI"].values
Y = processed_data["Y染色体浓度"].values

print("数据范围：   孕周：  BMI： Y染色体浓度：")
print("数据最大值:", np.array(X_week).max(), np.array(X_bmi).max(), np.array(Y).max())
print("数据最小值:", np.array(X_week).min(), np.array(X_bmi).min(), np.array(Y).min())
# 执行3D可视化
visualize_3d(X_week, X_bmi, Y)

# 执行显著性检验
significance_test(X_week, X_bmi, Y)


# 执行回归分析
linear_bmi_model, poly3_week_model, combined_model = perform_regression(
    X_week, X_bmi, Y
)


# 执行独立与复合拟合可视化
visualize_independent_and_combined_fit(
    X_week, X_bmi, Y, linear_bmi_model, poly3_week_model, combined_model
)
# 执行回归模型数学表达式输出
print_regression_expressions(linear_bmi_model, poly3_week_model, combined_model)

# 执行各维度回归曲线图绘制
plot_individual_regressions(X_week, X_bmi, Y, linear_bmi_model, poly3_week_model)


# 保存处理后的数据供后续分析使用
processed_data.to_excel("processed_data.xlsx", index=False)
print("\n处理后的数据已保存为'processed_data.xlsx'")
