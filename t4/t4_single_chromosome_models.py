import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve,
    auc,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.pipeline import Pipeline
import xgboost as xgb
import warnings
import joblib
from inspect import cleandoc

warnings.filterwarnings("ignore")
RANDOM_STATE = 42


plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False


class FetalAnomalyDetectorPerChromosome:
    def __init__(self):
        self.models = {}
        self.scalers = {}
        self.selected_features = []
        self.chromosomes = ["13", "18", "21"]

    def load_data(self, file_path):
        """加载数据"""
        try:
            # 读取女胎检测数据
            df_female = pd.read_excel(file_path, sheet_name="女胎检测数据")
            df_female["性别"] = 1  # 添加性别标识

            # 读取男胎检测数据
            df_male = pd.read_excel(file_path, sheet_name="男胎检测数据")
            df_male["性别"] = 0  # 添加性别标识

            # 合并两个DataFrame
            df = pd.concat([df_female, df_male], ignore_index=True)

            print(f"成功加载数据，共{len(df)}行{len(df.columns)}列")
            return df
        except Exception as e:
            print(f"加载数据失败: {e}")
            return None

    def preprocess_data(self, df: pd.DataFrame):
        """数据预处理"""
        # 检查数据基本信息
        print("数据基本信息:")
        print(df.info())

        # 检查缺失值
        print("\n缺失值情况:")
        print(df.isnull().sum())

        processed_data = df.drop_duplicates().copy()
        print(f"去重后数据形状: {processed_data.shape}")

        # 2. 清洗异常数据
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

        # 5. 采用箱线图法（IQR准则）将GC含量异常值删除
        q1 = processed_data["GC含量"].quantile(0.25)  # 计算下四分位数
        q3 = processed_data["GC含量"].quantile(0.75)  # 计算上四分位数
        iqr = q3 - q1  # 计算四分位距
        lower_bound = q1 - 1.5 * iqr  # 计算下限（Q1 - 1.5IQR）
        upper_bound = q3 + 1.5 * iqr  # 计算上限（Q3 + 1.5IQR）
        processed_data = processed_data[
            (processed_data["GC含量"] >= lower_bound)
            & (processed_data["GC含量"] <= upper_bound)
        ]

        # 采用箱线图法（IQR准则）清理半边在参考基因组上比对的比例
        q1 = processed_data["在参考基因组上比对的比例"].quantile(0.25)  # 计算下四分位数
        q3 = processed_data["在参考基因组上比对的比例"].quantile(0.75)  # 计算上四分位数
        iqr = q3 - q1  # 计算四分位距
        lower_bound = q1 - 1.5 * iqr  # 计算下限（Q1 - 1.5IQR）

        processed_data = processed_data[
            (processed_data["在参考基因组上比对的比例"] >= lower_bound)
        ]

        # 采用箱线图法（IQR准则）重复段读数比例
        q1 = processed_data["重复读段的比例"].quantile(0.25)  # 计算下四分位数
        q3 = processed_data["重复读段的比例"].quantile(0.75)  # 计算上四分位数
        iqr = q3 - q1  # 计算四分位距
        upper_bound = q3 + 1.5 * iqr  # 计算上限（Q3 + 1.5IQR）

        processed_data = processed_data[
            (processed_data["重复读段的比例"] <= upper_bound)
        ]

        # 采用箱线图法（IQR准则）清理被过滤读段数比例
        q1 = processed_data["被过滤掉读段数的比例"].quantile(0.25)  # 计算下四分位数
        q3 = processed_data["被过滤掉读段数的比例"].quantile(0.75)  # 计算上四分位数
        iqr = q3 - q1  # 计算四分位距
        upper_bound = q3 + 1.5 * iqr  # 计算上限（Q3 + 1.5IQR）

        processed_data = processed_data[
            (processed_data["被过滤掉读段数的比例"] <= upper_bound)
        ]

        print("箱线图清理后数据形状: ", processed_data.shape)

        # 8. 计算怀孕次数
        processed_data["怀孕次数"] = processed_data["怀孕次数"].apply(
            lambda x: 3 if x == "≥3" else int(x)
        )

        print(f"预处理后数据形状: {processed_data.shape}")

        # 为每个染色体创建单独的二分类目标变量
        # 1表示异常，0表示健康
        for chrom in self.chromosomes:
            processed_data[f"{chrom}号染色体异常"] = processed_data[
                "染色体的非整倍体"
            ].apply(lambda x: 1 if pd.notna(x) and chrom in str(x) else 0)

        processed_data["胎儿是否健康"] = processed_data["胎儿是否健康"].apply(
            lambda x: 1 if x == "是" else 0
        )

        # 9. 特征选择

        # 选择特征列
        feature_columns = [
            "孕妇BMI",
            "原始读段数",
            "在参考基因组上比对的比例",
            "重复读段的比例",
            "唯一比对的读段数",
            "GC含量",
            "13号染色体的Z值",
            "18号染色体的Z值",
            "21号染色体的Z值",
            "X染色体的Z值",
            "X染色体浓度",
            "13号染色体的GC含量",
            "18号染色体的GC含量",
            "21号染色体的GC含量",
            "被过滤掉读段数的比例",
            "年龄",
            "检测孕周",
            "性别",
        ]

        # 确保所有特征列都存在
        available_features = [col for col in feature_columns if col in df.columns]
        print(f"\n可用特征: {available_features}")

        # 处理可能的缺失值
        target_columns = [f"{chrom}号染色体异常" for chrom in self.chromosomes]
        processed_data = processed_data.dropna(
            subset=available_features + target_columns
        )

        self.selected_features = available_features
        return processed_data

    def feature_engineering(self, df):
        """特征工程"""
        # 添加一些衍生特征
        # if "原始读段数" in df.columns and "唯一比对的读段数" in df.columns:
        #     df["唯一比对率"] = df["唯一比对的读段数"] / df["原始读段数"]
        #     self.selected_features.append("唯一比对率")

        # # BMI分类特征
        # if "孕妇BMI" in df.columns:
        #     df["BMI分类"] = pd.cut(
        #         df["孕妇BMI"], bins=[0, 18.5, 24, 28, float("inf")], labels=[0, 1, 2, 3]
        #     )  # 偏瘦、正常、超重、肥胖
        #     self.selected_features.append("BMI分类")

        return df

    def train_model_for_chromosome(self, df, chromosome):
        """为单个染色体训练二分类模型"""
        # 准备特征和目标变量
        X = df[self.selected_features]
        y = df[f"{chromosome}号染色体异常"]

        # 划分训练集和测试集
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, stratify=y, random_state=RANDOM_STATE
        )

        # 定义模型和参数网格
        models = {
            "xgboost": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "classifier",
                        xgb.XGBClassifier(
                            use_label_encoder=False, eval_metric="logloss"
                        ),
                    ),
                ]
            ),
            "random_forest": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("classifier", RandomForestClassifier(random_state=RANDOM_STATE)),
                ]
            ),
            "logistic": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "classifier",
                        LogisticRegression(max_iter=10000, class_weight="balanced"),
                    ),
                ]
            ),
            "svm": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "classifier",
                        SVC(
                            probability=True,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
        }

        param_grids = {
            "xgboost": {
                "classifier__n_estimators": [100, 200, 300, 400],
                "classifier__max_depth": [i for i in range(1, 10)],
                "classifier__learning_rate": [0.01, 0.1, 0.2],
            },
            "random_forest": {
                "classifier__n_estimators": [50, 100, 200],
                "classifier__max_depth": [None, 10, 20, 30],
            },
            "logistic": {
                "classifier__C": [i / 10 for i in range(1, 1000, 10)],
                "classifier__penalty": ["l1", "l2"],
                "classifier__solver": ["liblinear"],
            },
            "svm": {
                "classifier__C": [i / 10 for i in range(1, 1000, 10)],
                "classifier__kernel": ["linear", "rbf", "poly", "sigmoid"],
            },
        }

        # 训练并评估多个模型
        best_score = 0
        best_model = None
        best_params = None
        model_results = {}

        for model_name in models:
            grid_search = GridSearchCV(
                models[model_name],
                param_grids[model_name],
                cv=5,
                scoring=["accuracy", "precision", "recall", "f1"],  # 使用多种评估指标
                refit="recall",  # 明确指定使用f1指标来选择最佳模型
                n_jobs=-1,
            )
            grid_search.fit(X_train, y_train)

            # 保存模型和结果
            model_results[model_name] = {
                "model": grid_search.best_estimator_,
                "params": grid_search.best_params_,
                "score": grid_search.best_score_,
            }

            # 更新最佳模型
            if grid_search.best_score_ > best_score:
                best_score = grid_search.best_score_
                best_model = grid_search.best_estimator_
                best_params = grid_search.best_params_

        # 对于21号染色体，强制使用logistic模型作为默认模型
        if chromosome == "21" and "logistic" in model_results:
            best_model = model_results["logistic"]["model"]
            best_params = model_results["logistic"]["params"]
            best_score = model_results["logistic"]["score"]
            print(f"对于{chromosome}号染色体，已强制使用logistic模型作为最佳模型")

        # 保存所有模型结果
        self.models[chromosome] = model_results

        if not best_model:
            raise ValueError("没有找到最佳模型")

        # 在测试集上评估最佳模型
        y_pred = best_model.predict(X_test)
        y_pred_proba = (
            best_model.predict_proba(X_test)[:, 1]
            if hasattr(best_model, "predict_proba")
            else None
        )

        # 计算评估指标
        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred),
            "recall": recall_score(y_test, y_pred),
            "f1": f1_score(y_test, y_pred),
        }

        print(f"\n{chromosome}号染色体最佳模型性能:")

        print("最佳模型:")
        print(best_model)
        # 输出分类报告
        print("\n分类报告:")
        print(classification_report(y_test, y_pred, target_names=["健康", "异常"]))

        # 保存标准化器
        self.scalers[chromosome] = best_model.named_steps["scaler"]

        return X_test, y_test, best_model, y_pred, y_pred_proba, metrics

    def train_all_models(self, df):
        """为所有染色体训练模型"""
        results = {}

        for chromosome in self.chromosomes:
            print(f"\n开始为{chromosome}号染色体训练模型...")
            X_test, y_test, best_model, y_pred, y_pred_proba, metrics = (
                self.train_model_for_chromosome(df, chromosome)
            )

            # 保存结果
            results[chromosome] = {
                "X_test": X_test,
                "y_test": y_test,
                "best_model": best_model,
                "y_pred": y_pred,
                "y_pred_proba": y_pred_proba,
                "metrics": metrics,
            }

        return results

    def plot_combined_confusion_matrices(self, results):
        """为所有染色体绘制混淆矩阵并整合到一个图中"""
        plt.figure(figsize=(18, 6))

        for i, chromosome in enumerate(self.chromosomes):
            plt.subplot(1, len(self.chromosomes), i + 1)
            cm = confusion_matrix(
                results[chromosome]["y_test"], results[chromosome]["y_pred"]
            )

            # 计算百分比
            cm_percent = cm / cm.sum(axis=1)[:, np.newaxis] * 100

            # 创建文本标签，同时显示实际数值和百分比
            labels = np.array(
                [
                    [f"{val}\n({pct:.1f}%)" for val, pct in zip(row, row_pct)]
                    for row, row_pct in zip(cm, cm_percent)
                ]
            )

            sns.heatmap(
                cm,
                annot=labels,
                fmt="",
                cmap="Blues",
                xticklabels=["健康", "异常"],
                yticklabels=["健康", "异常"],
            )
            plt.xlabel("预测类别")
            plt.ylabel("实际类别")
            plt.title(f"{chromosome}号染色体混淆矩阵")

        plt.tight_layout()
        plt.savefig("combined_confusion_matrices.png")
        plt.close()
        print("\n混淆矩阵图已保存为 'combined_confusion_matrices.png'")

    def plot_combined_roc_curves(self, results):
        """为所有染色体绘制ROC曲线并整合到一个图中"""
        plt.figure(figsize=(10, 8))

        colors = ["blue", "green", "red"]
        for i, (chromosome, color) in enumerate(zip(self.chromosomes, colors)):
            y_test = results[chromosome]["y_test"]
            y_pred_proba = results[chromosome]["y_pred_proba"]

            if y_pred_proba is not None:
                fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
                roc_auc = auc(fpr, tpr)

                plt.plot(
                    fpr,
                    tpr,
                    color=color,
                    lw=2,
                    label=f"{chromosome}号染色体 ROC曲线 (AUC = {roc_auc:.3f})",
                )

        # 添加对角线参考线
        plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")

        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel("假阳性率")
        plt.ylabel("真阳性率")
        plt.title("各染色体异常检测ROC曲线比较")
        plt.legend(loc="lower right")

        plt.tight_layout()
        plt.savefig("combined_roc_curves.png")
        plt.close()
        print("ROC曲线图已保存为 'combined_roc_curves.png'")

    def plot_model_performance_comparison(self, results):
        """比较所有染色体模型的性能指标"""
        metrics = ["accuracy", "precision", "recall", "f1"]
        metric_names = {
            "accuracy": "准确率",
            "precision": "精确率",
            "recall": "召回率",
            "f1": "F1分数",
        }

        # 准备数据
        data = []
        for chromosome in self.chromosomes:
            for metric in metrics:
                data.append(
                    {
                        "染色体": f"{chromosome}号",
                        "指标": metric_names[metric],
                        "值": results[chromosome]["metrics"][metric],
                    }
                )

        df_metrics = pd.DataFrame(data)

        # 创建图表
        plt.figure(figsize=(12, 8))
        sns.barplot(x="染色体", y="值", hue="指标", data=df_metrics, palette="muted")

        # 设置图表属性
        plt.title("各染色体异常检测模型性能指标比较")
        plt.ylim(0, 1.1)  # 设置y轴范围
        plt.grid(True, axis="y", linestyle="--", alpha=0.7)

        # 在每个柱状图上添加数值标签
        for p in plt.gca().patches:
            height = p.get_bbox().height  # type: ignore
            plt.gca().text(
                p.get_x() + p.get_width() / 2.0,  # type: ignore
                height + 0.02,
                f"{height:.3f}",
                ha="center",
                fontsize=9,
            )

        plt.tight_layout()
        plt.savefig("model_performance_comparison.png")
        plt.close()
        print("模型性能比较图已保存为 'model_performance_comparison.png'")

    def plot_feature_importance_per_chromosome(self, results):
        """绘制每个染色体模型的特征重要性"""
        plt.figure(figsize=(18, 6))

        for i, chromosome in enumerate(self.chromosomes):
            plt.subplot(1, len(self.chromosomes), i + 1)

            model = results[chromosome]["best_model"].named_steps["classifier"]
            importances = None

            # 获取特征和目标数据用于排列特征重要性计算
            X_test = results[chromosome]["X_test"]
            y_test = results[chromosome]["y_test"]

            # 处理不同类型的分类器
            if hasattr(model, "feature_importances_"):
                importances = model.feature_importances_
            elif hasattr(model, "coef_"):
                importances = np.abs(model.coef_[0])
            else:
                # 对于没有内置特征重要性的模型(如使用poly核的SVC)，使用排列特征重要性
                # 先获取模型性能基准
                from sklearn.inspection import permutation_importance

                # 计算排列特征重要性
                result = permutation_importance(
                    model,
                    X_test,
                    y_test,
                    n_repeats=10,
                    random_state=RANDOM_STATE,
                    scoring="recall",
                )
                importances = result["importances_mean"]

            if importances is not None:
                # 获取前10个重要特征
                indices = np.argsort(importances)[::-1]  # type: ignore
                plt.bar(range(len(indices)), importances[indices], align="center")
                plt.xticks(
                    range(len(indices)),
                    [self.selected_features[i] for i in indices],
                    rotation=90,
                )
                plt.xlim([-1, len(indices)])
                plt.title(f"{chromosome}号染色体模型特征重要性")

        plt.tight_layout()
        plt.savefig("feature_importance_per_chromosome.png")
        plt.close()
        print("特征重要性图已保存为 'feature_importance_per_chromosome.png'")

    def save_models(self, file_path_base="fetal_anomaly_model_"):
        """保存所有模型"""
        all_data = {
            "models": self.models,
            "scalers": self.scalers,
            "selected_features": self.selected_features,
            "chromosomes": self.chromosomes,
        }

        joblib.dump(all_data, f"{file_path_base}all.pkl")
        print(f"\n所有模型已保存至 {file_path_base}all.pkl")

    def get_prediction_logic(self, chromosome):
        """获取特定染色体的预测逻辑"""
        if chromosome not in self.models:
            raise ValueError(f"未为{chromosome}号染色体训练模型")

        logic = cleandoc(f"""
        {chromosome}号染色体异常判定方法：
        
        1. 关键特征分析：
        {{feature_importance}}
        
        2. 判定流程：
        - 收集孕妇的BMI、{chromosome}号染色体Z值、GC含量、读段数等关键指标
        - 通过标准化处理后输入到模型中
        - 模型综合各特征给出健康/异常的判定结果
        
        3. 阈值设定：
        - 当预测概率超过0.5时，判定为异常；否则判定为健康
        - 实际应用中可根据需求调整阈值以平衡灵敏度和特异度
        
        4. 判定依据：
        - {chromosome}号染色体的Z值偏离正常范围
        - 测序数据质量指标（如比对率、重复读段比例等）
        - 孕妇的BMI等生理指标
        """)

        # 获取特征重要性信息
        model = self.models[chromosome][list(self.models[chromosome].keys())[0]][
            "model"
        ].named_steps["classifier"]
        feature_importance_text = ""
        importances = None

        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
        elif hasattr(model, "coef_"):
            importances = np.abs(model.coef_[0])
        else:
            # 尝试使用排列特征重要性获取特征重要性信息
            try:
                from sklearn.inspection import permutation_importance

                # 获取最后一次训练的测试数据
                # 注意：如果这个方法在模型训练后立即调用，那么可以直接使用训练时的数据
                # 这里只是一个示例实现，实际应用中可能需要调整
                from sklearn.datasets import make_classification

                # 创建一个小的示例数据集来计算排列特征重要性
                X_sample, y_sample = make_classification(
                    n_samples=100,
                    n_features=len(self.selected_features),
                    random_state=RANDOM_STATE,
                )
                # 使用模型预测来确保它已准备好
                model.predict(X_sample)
                # 计算排列特征重要性
                result = permutation_importance(
                    model,
                    X_sample,
                    y_sample,
                    n_repeats=5,
                    random_state=RANDOM_STATE,
                    scoring="accuracy",
                )
                importances = result["importances_mean"]
            except Exception as e:
                feature_importance_text = "   - 模型类型不支持直接获取特征重要性\n"

        # 如果成功获取到了重要性信息，就生成特征重要性文本
        if importances is not None:
            indices = np.argsort(importances)[::-1]  # type: ignore
            for i, idx in enumerate(indices[:10]):  # 只显示前10个重要特征
                if idx < len(self.selected_features):  # 确保索引有效
                    feature_importance_text += (
                        f"   - {self.selected_features[idx]}: {importances[idx]:.4f}\n"
                    )
        elif not feature_importance_text:
            feature_importance_text = "   - 无法获取特征重要性信息\n"

        return logic.format(feature_importance=feature_importance_text)

    def generate_comprehensive_report(
        self, results, file_path="染色体异常检测综合报告.txt"
    ):
        """生成综合报告"""
        with open(file_path, "w", encoding="utf-8") as f:
            f.write("======= 染色体异常检测综合报告 =======\n\n")

            for chromosome in self.chromosomes:
                f.write(f"\n== {chromosome}号染色体异常检测结果 ==\n")
                f.write("\n最佳模型性能指标：\n")
                metrics = results[chromosome]["metrics"]
                f.write(f"准确率: {metrics['accuracy']:.4f}\n")
                f.write(f"精确率: {metrics['precision']:.4f}\n")
                f.write(f"召回率: {metrics['recall']:.4f}\n")
                f.write(f"F1分数: {metrics['f1']:.4f}\n")

                # 写入预测逻辑
                f.write(f"\n{chromosome}号染色体异常判定逻辑：\n")
                f.write(self.get_prediction_logic(chromosome))
                f.write("\n\n")

            f.write("======= 报告结束 =======")

        print(f"\n综合报告已保存至 '{file_path}'")


# 主函数
if __name__ == "__main__":
    # 创建异常检测器实例
    detector = FetalAnomalyDetectorPerChromosome()

    # 加载数据
    print("开始加载数据...")
    data = detector.load_data("e:/work/数模/2025CUMCM/data/附件.xlsx")

    if data is not None and len(data) > 0:
        # 数据预处理
        print("\n开始数据预处理...")
        processed_data = detector.preprocess_data(data)

        # 特征工程
        print("\n开始特征工程...")
        engineered_data = detector.feature_engineering(processed_data)

        # 训练所有染色体的模型
        print("\n开始训练所有染色体的模型...")
        results = detector.train_all_models(engineered_data)

        # 绘制混淆矩阵
        print("\n开始绘制混淆矩阵...")
        detector.plot_combined_confusion_matrices(results)

        # 绘制ROC曲线
        print("开始绘制ROC曲线...")
        detector.plot_combined_roc_curves(results)

        # 绘制模型性能比较图
        print("开始绘制模型性能比较图...")
        detector.plot_model_performance_comparison(results)

        # 绘制特征重要性图
        print("开始绘制特征重要性图...")
        detector.plot_feature_importance_per_chromosome(results)

        # 生成综合报告
        print("\n开始生成综合报告...")
        detector.generate_comprehensive_report(results)

        # 保存模型
        detector.save_models()

        print("\n女胎染色体异常检测模型训练完成！")
    else:
        print("没有足够的数据进行模型训练。")
