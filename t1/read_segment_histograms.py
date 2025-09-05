import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

# 设置中文字体
font = FontProperties(fname="C:\\Windows\\Fonts\\simhei.ttf", size=10)
plt.rcParams["axes.unicode_minus"] = False  # 解决负号显示问题

# 读取数据
df = pd.read_excel("./data/附件.xlsx")

# 创建直方图
fig, axes = plt.subplots(1, 4, figsize=(18, 6))

# 比对比例直方图
axes[0].hist(
    df["在参考基因组上比对的比例"], bins=90, color="skyblue", edgecolor="black"
)
axes[0].set_title("在参考基因组上比对的比例分布", fontproperties=font)
axes[0].set_xlabel("比例", fontproperties=font)
axes[0].set_ylabel("频数", fontproperties=font)
axes[0].grid(axis="y", linestyle="--", alpha=0.7)

# 重复读段比例直方图
axes[1].hist(df["重复读段的比例"], bins=30, color="lightgreen", edgecolor="black")
axes[1].set_title("重复读段比例分布", fontproperties=font)
axes[1].set_xlabel("比例", fontproperties=font)
axes[1].set_ylabel("频数", fontproperties=font)
axes[1].grid(axis="y", linestyle="--", alpha=0.7)

# 被过滤掉读段数比例直方图
axes[2].hist(df["被过滤掉读段数的比例"], bins=30, color="salmon", edgecolor="black")
axes[2].set_title("被过滤读段比例分布", fontproperties=font)
axes[2].set_xlabel("比例", fontproperties=font)
axes[2].set_ylabel("频数", fontproperties=font)
axes[2].grid(axis="y", linestyle="--", alpha=0.7)

axes[3].hist(df["Y染色体浓度"], bins=30, color="salmon", edgecolor="black")
axes[3].set_title("Y染色体浓度分布", fontproperties=font)
axes[3].set_xlabel("浓度", fontproperties=font)
axes[3].set_ylabel("频数", fontproperties=font)
axes[3].grid(axis="y", linestyle="--", alpha=0.7)


# 调整布局并保存
plt.tight_layout()
plt.savefig("read_segment_histograms.png", dpi=300, bbox_inches="tight")
plt.show()
