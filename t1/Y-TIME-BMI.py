from pandas import read_excel
from matplotlib import pyplot as plt

plt.rcParams["font.sans-serif"] = ["SimHei"]

data = read_excel("./data/附件.xlsx", sheet_name="男胎检测数据")

# 准备数据列表用于多图展示
days = []
BMIs = []
y_concentrations = []

for i in data.iloc:
    time = i["检测孕周"].split("w")
    day = int(time[0]) * 7
    if time[1]:
        day += int(time[1])

    days.append(day)
    BMIs.append(i["孕妇BMI"])
    y_concentrations.append(i["Y染色体浓度"])

# 创建2x2布局的图形窗口
fig = plt.figure(figsize=(15, 12))

# 三维图 (主视图)
ax1 = fig.add_subplot(221, projection="3d")
ax1.scatter(days, BMIs, y_concentrations, c="blue", alpha=0.6)  # type: ignore
ax1.set_xlabel("孕周")
ax1.set_ylabel("孕妇BMI")
ax1.set_zlabel("Y染色体浓度")
ax1.set_title("三维数据视图")

# XY平面投影 (俯视图 - 孕周 vs BMI)
ax2 = fig.add_subplot(222)
ax2.scatter(days, BMIs, c="red", alpha=0.6)
ax2.set_xlabel("孕周")
ax2.set_ylabel("孕妇BMI")
ax2.set_title("XY平面投影 (孕周 vs BMI)")
ax2.grid(True)

# XZ平面投影 (侧视图 - 孕周 vs Y染色体浓度)
ax3 = fig.add_subplot(223)
ax3.scatter(days, y_concentrations, c="green", alpha=0.6)
ax3.set_xlabel("孕周")
ax3.set_ylabel("Y染色体浓度")
ax3.set_title("XZ平面投影 (孕周 vs Y染色体浓度)")
ax3.grid(True)

# YZ平面投影 (侧视图 - BMI vs Y染色体浓度)
ax4 = fig.add_subplot(224)
ax4.scatter(BMIs, y_concentrations, c="purple", alpha=0.6)
ax4.set_xlabel("孕妇BMI")
ax4.set_ylabel("Y染色体浓度")
ax4.set_title("YZ平面投影 (BMI vs Y染色体浓度)")
ax4.grid(True)

# 调整子图间距
plt.tight_layout()
plt.show()
