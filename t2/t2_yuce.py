from pandas import DataFrame, read_excel
from matplotlib import pyplot as plt

plt.rcParams["font.sans-serif"] = ["SimHei"]

data = read_excel("./bmi_clustering_results/聚类分析数据.xlsx")
data = DataFrame(data)


plt.scatter(data["BMI"], data["预测达标时间"])
plt.xlabel("BMI")
plt.ylabel("预测达标时间")
plt.title("BMI与预测达标时间的关系")
plt.grid(True)
plt.legend()

plt.show()
