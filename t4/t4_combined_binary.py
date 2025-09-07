import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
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
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.combine import SMOTEENN, SMOTETomek
import xgboost as xgb
import warnings
import joblib
from inspect import cleandoc

warnings.filterwarnings("ignore")
RANDOM_STATE = 42


plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False


class FetalAnomalyDetectorBinary:
    def __init__(self):
        self.model = None
        self.scaler = None
        self.selected_features = []
        self.chromosomes = ["13", "18", "21"]
        # 采样策略选项
        self.sampling_strategies = {
            "none": None,
            "smote": SMOTE(random_state=RANDOM_STATE),
            "undersample": RandomUnderSampler(random_state=RANDOM_STATE),
            "smoteenn": SMOTEENN(random_state=RANDOM_STATE),
            "smotetomek": SMOTETomek(random_state=RANDOM_STATE),
        }

    def load_data(self, file_path):
        """加载数据"""
        try:
            # 读取女胎检测数据
            df_female = pd.read_excel(file_path, sheet_name="女胎检测数据")
            df_female["性别"] = 1  # 添加性别标识

            # # 读取男胎检测数据
            # df_male = pd.read_excel(file_path, sheet_name="男胎检测数据")
            # df_male["性别"] = 0  # 添加性别标识

            # 合并两个DataFrame
            df = pd.concat([df_female], ignore_index=True)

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

        # 创建整体二分类目标变量 - 1表示任何染色体异常，0表示全部正常
        processed_data["染色体是否异常"] = processed_data["染色体的非整倍体"].apply(
            lambda x: 1 if pd.notna(x) and x != "" else 0
        )

        # 保持胎儿是否健康的标签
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
        target_column = ["染色体是否异常"]
        processed_data = processed_data.dropna(
            subset=available_features + target_column
        )

        self.selected_features = available_features
        return processed_data

    def perform_sampling(self, X, y, sampling_strategy="none"):
        """执行数据采样优化"""
        if (
            sampling_strategy == "none"
            or sampling_strategy not in self.sampling_strategies
        ):
            print("不进行采样优化")
            return X, y

        sampler = self.sampling_strategies[sampling_strategy]
        print(f"应用采样策略: {sampling_strategy}")

        # 记录采样前的类别分布
        original_counts = pd.Series(y).value_counts()
        print(f"采样前类别分布: {original_counts.to_dict()}")

        # 执行采样
        X_resampled, y_resampled = sampler.fit_resample(X, y)

        # 记录采样后的类别分布
        resampled_counts = pd.Series(y_resampled).value_counts()
        print(f"采样后类别分布: {resampled_counts.to_dict()}")

        return X_resampled, y_resampled

    def noise_data(self, df: pd.DataFrame):
        """添加噪声数据"""

        # 在原数据的基础上，添加一些随机噪声数据，再合并回原数据

        noise_data = df.sample(
            frac=1, random_state=RANDOM_STATE
        )  # 随机抽取100%的数据作为噪声数据

        np.random.seed(RANDOM_STATE)

        range_ = 0.05

        # 为噪声数据添加随机噪声
        noise_data["孕妇BMI"] = noise_data["孕妇BMI"].apply(
            lambda x: x + x * np.random.normal(-range_, range_)
        )
        noise_data["原始读段数"] = noise_data["原始读段数"].apply(
            lambda x: x + x * np.random.normal(-range_, range_)
        )
        noise_data["在参考基因组上比对的比例"] = noise_data[
            "在参考基因组上比对的比例"
        ].apply(lambda x: x + x * np.random.normal(-range_, range_))
        noise_data["重复读段的比例"] = noise_data["重复读段的比例"].apply(
            lambda x: x + x * np.random.normal(-range_, range_)
        )
        noise_data["唯一比对的读段数"] = noise_data["唯一比对的读段数"].apply(
            lambda x: x + x * np.random.normal(-range_, range_)
        )
        noise_data["GC含量"] = noise_data["GC含量"].apply(
            lambda x: x + x * np.random.normal(-range_, range_)
        )
        noise_data["13号染色体的Z值"] = noise_data["13号染色体的Z值"].apply(
            lambda x: x + x * np.random.normal(-range_, range_)
        )
        noise_data["18号染色体的Z值"] = noise_data["18号染色体的Z值"].apply(
            lambda x: x + x * np.random.normal(-range_, range_)
        )
        noise_data["21号染色体的Z值"] = noise_data["21号染色体的Z值"].apply(
            lambda x: x + x * np.random.normal(-range_, range_)
        )
        noise_data["X染色体的Z值"] = noise_data["X染色体的Z值"].apply(
            lambda x: x + x * np.random.normal(-range_, range_)
        )
        noise_data["X染色体浓度"] = noise_data["X染色体浓度"].apply(
            lambda x: x + x * np.random.normal(-range_, range_)
        )
        noise_data["13号染色体的GC含量"] = noise_data["13号染色体的GC含量"].apply(
            lambda x: x + x * np.random.normal(-range_, range_)
        )
        noise_data["18号染色体的GC含量"] = noise_data["18号染色体的GC含量"].apply(
            lambda x: x + x * np.random.normal(-range_, range_)
        )
        noise_data["21号染色体的GC含量"] = noise_data["21号染色体的GC含量"].apply(
            lambda x: x + x * np.random.normal(-range_, range_)
        )
        noise_data["被过滤掉读段数的比例"] = noise_data["被过滤掉读段数的比例"].apply(
            lambda x: x + x * np.random.normal(-range_, range_)
        )
        noise_data["检测孕周"] = noise_data["检测孕周"].apply(
            lambda x: x + x * np.random.normal(-range_, range_)
        )

        # 合并原数据和噪声数据
        df = pd.concat([df, noise_data], axis=0)

        return df

    def train_model(self, df, sampling_strategy="none", test_size=0.3):
        """训练整体二分类模型，支持数据采样优化"""

        # 添加噪声数据
        df = self.noise_data(df)

        # 准备特征和目标变量
        X = df[self.selected_features]
        y = df["染色体是否异常"]

        # 划分训练集和测试集
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE
        )

        # 对训练集进行采样优化
        X_train_resampled, y_train_resampled = self.perform_sampling(
            X_train, y_train, sampling_strategy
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

        # 使用分层交叉验证
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

        for model_name in models:
            grid_search = GridSearchCV(
                models[model_name],
                param_grids[model_name],
                cv=cv,
                scoring=["accuracy", "precision", "recall", "f1"],  # 使用多种评估指标
                refit="f1",  # 使用recall指标来选择最佳模型，因为在医疗检测中召回率很重要
                n_jobs=10,
            )
            grid_search.fit(X_train_resampled, y_train_resampled)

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

        if not best_model:
            raise ValueError("没有找到最佳模型")

        # 保存最佳模型
        self.model = best_model

        # 保存标准化器
        self.scaler = best_model.named_steps["scaler"]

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

        print("\n最佳模型性能:")
        print("最佳模型:")
        print(best_model)
        # 输出分类报告
        print("\n分类报告:")
        print(classification_report(y_test, y_pred, target_names=["正常", "异常"]))

        # 返回结果
        return X_test, y_test, best_model, y_pred, y_pred_proba, metrics, model_results

    def plot_confusion_matrix(self, y_test, y_pred):
        """绘制混淆矩阵"""
        plt.figure(figsize=(8, 6))
        cm = confusion_matrix(y_test, y_pred)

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
            xticklabels=["正常", "异常"],
            yticklabels=["正常", "异常"],
        )
        plt.xlabel("预测类别")
        plt.ylabel("实际类别")
        plt.title("染色体异常检测混淆矩阵")

        plt.tight_layout()
        plt.savefig("confusion_matrix.png")
        plt.close()
        print("\n混淆矩阵图已保存为 'confusion_matrix.png'")

    def plot_roc_curve(self, y_test, y_pred_proba):
        """绘制ROC曲线"""
        if y_pred_proba is None:
            print("模型不支持概率预测，无法绘制ROC曲线")
            return

        plt.figure(figsize=(8, 6))

        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        roc_auc = auc(fpr, tpr)

        plt.plot(
            fpr,
            tpr,
            color="blue",
            lw=2,
            label=f"ROC曲线 (AUC = {roc_auc:.3f})",
        )

        # 添加对角线参考线
        plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")

        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel("假阳性率")
        plt.ylabel("真阳性率")
        plt.title("染色体异常检测ROC曲线")
        plt.legend(loc="lower right")

        plt.tight_layout()
        plt.savefig("roc_curve.png")
        plt.close()
        print("ROC曲线图已保存为 'roc_curve.png'")

    def plot_model_performance_comparison(self, model_results):
        """比较所有模型的性能指标"""
        metrics = ["accuracy", "precision", "recall", "f1"]
        metric_names = {
            "accuracy": "准确率",
            "precision": "精确率",
            "recall": "召回率",
            "f1": "F1分数",
        }

        # 准备数据
        data = []
        for model_name, result in model_results.items():
            # 使用交叉验证的最佳分数进行比较
            # 这比尝试重新访问训练数据更可靠
            data.append(
                {
                    "模型": model_name,
                    "指标": "交叉验证分数",
                    "值": result["score"],
                }
            )

            # 存储模型参数摘要
            param_summary = ", ".join(
                [f"{k.split('__')[-1]}={v}" for k, v in result["params"].items()]
            )
            print(f"{model_name} 最佳参数: {param_summary}")

        df_metrics = pd.DataFrame(data)

        # 创建图表
        plt.figure(figsize=(12, 8))
        sns.barplot(x="模型", y="值", hue="指标", data=df_metrics, palette="muted")

        # 设置图表属性
        plt.title("不同模型性能指标比较")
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

    def plot_feature_importance(self, model, X_test):
        """绘制特征重要性"""
        plt.figure(figsize=(12, 8))

        classifier = model.named_steps["classifier"]
        importances = None

        # 处理不同类型的分类器
        if hasattr(classifier, "feature_importances_"):
            importances = classifier.feature_importances_
        elif hasattr(classifier, "coef_"):
            importances = np.abs(classifier.coef_[0])
        else:
            # 对于没有内置特征重要性的模型(如使用poly核的SVC)，使用排列特征重要性
            from sklearn.inspection import permutation_importance

            # 计算排列特征重要性
            result = permutation_importance(
                model,
                X_test,
                X_test.index,  # 使用索引作为伪标签进行演示
                n_repeats=10,
                random_state=RANDOM_STATE,
                scoring="recall",
            )
            importances = result["importances_mean"]

        if importances is not None:
            indices = np.argsort(importances)[::-1]  # type: ignore
            plt.bar(range(len(indices)), importances[indices], align="center")
            plt.xticks(
                range(len(indices)),
                [self.selected_features[i] for i in indices],
                rotation=90,
            )
            plt.xlim([-1, len(indices)])
            plt.title("模型特征重要性")

            # 添加数值标签
            for i, v in enumerate(importances[indices]):
                plt.text(i, v + 0.01, f"{v:.4f}", ha="center", fontsize=9)

        plt.tight_layout()
        plt.savefig("feature_importance.png")
        plt.close()
        print("特征重要性图已保存为 'feature_importance.png'")

    def save_model(self, file_path="fetal_anomaly_binary_model.pkl"):
        """保存模型"""
        if not self.model:
            print("没有训练好的模型可供保存")
            return

        all_data = {
            "model": self.model,
            "scaler": self.scaler,
            "selected_features": self.selected_features,
        }

        joblib.dump(all_data, file_path)
        print(f"\n模型已保存至 {file_path}")

    def compare_sampling_strategies(self, df):
        """比较不同采样策略的效果"""
        print("\n=== 比较不同采样策略的效果 ===")

        # 采样策略比较结果存储
        results = {}

        # 准备原始数据分布信息
        y_original = df["染色体是否异常"]
        original_distribution = pd.Series(y_original).value_counts()
        print(f"原始数据分布: {original_distribution.to_dict()}")
        print(f"异常样本比例: {original_distribution[1] / len(y_original):.4f}")

        # 比较不同的采样策略
        for strategy in ["none", "smote", "undersample", "smoteenn", "smotetomek"]:
            print(f"\n测试采样策略: {strategy}")

            try:
                # 使用当前采样策略训练模型
                X_test, y_test, model, y_pred, y_pred_proba, metrics, _ = (
                    self.train_model(df.copy(), sampling_strategy=strategy)
                )

                # 记录结果
                results[strategy] = {
                    "metrics": metrics,
                    "y_pred": y_pred,
                    "y_test": y_test,
                }

                # 打印性能指标
                print(f"  准确率: {metrics['accuracy']:.4f}")
                print(f"  精确率: {metrics['precision']:.4f}")
                print(f"  召回率: {metrics['recall']:.4f}")
                print(f"  F1分数: {metrics['f1']:.4f}")

            except Exception as e:
                print(f"  应用{strategy}采样策略时出错: {e}")
                results[strategy] = {"error": str(e)}

        # 绘制不同采样策略的性能对比图
        self.plot_sampling_strategy_comparison(results)

        return results

    def plot_sampling_strategy_comparison(self, results):
        """绘制不同采样策略的性能对比图"""
        # 准备数据
        plot_data = []
        metrics = ["accuracy", "precision", "recall", "f1"]
        metric_names = {
            "accuracy": "准确率",
            "precision": "精确率",
            "recall": "召回率",
            "f1": "F1分数",
        }

        for strategy, result in results.items():
            if "error" not in result:
                for metric in metrics:
                    plot_data.append(
                        {
                            "采样策略": strategy,
                            "指标": metric_names[metric],
                            "值": result["metrics"][metric],
                        }
                    )

        if not plot_data:
            print("没有可用的采样策略性能数据进行绘图")
            return

        df_plot = pd.DataFrame(plot_data)

        # 创建图表
        plt.figure(figsize=(12, 8))
        sns.barplot(x="采样策略", y="值", hue="指标", data=df_plot, palette="muted")

        # 设置图表属性
        plt.title("不同采样策略的性能指标对比")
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
        plt.savefig("sampling_strategy_comparison.png")
        plt.close()
        print("\n采样策略性能对比图已保存为 'sampling_strategy_comparison.png'")

    def get_prediction_logic(self):
        """获取预测逻辑"""
        if not self.model:
            raise ValueError("未训练模型")

        # 获取特征重要性信息
        model = self.model.named_steps["classifier"]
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

                # 创建一个小的示例数据集来计算排列特征重要性
                from sklearn.datasets import make_classification

                X_sample, _ = make_classification(
                    n_samples=100,
                    n_features=len(self.selected_features),
                    random_state=RANDOM_STATE,
                )

                # 计算排列特征重要性
                result = permutation_importance(
                    self.model,
                    X_sample,
                    np.zeros(100),  # 伪标签
                    n_repeats=50,
                    random_state=RANDOM_STATE,
                    scoring=["accuracy", "precision", "recall", "f1"],
                    n_jobs=-1,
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

        logic = cleandoc("""
        染色体异常判定方法：
        
        1. 关键特征分析：
        {feature_importance}
        
        2. 判定流程：
        - 收集孕妇的BMI、各染色体Z值、GC含量、读段数等关键指标
        - 通过标准化处理后输入到模型中
        - 模型综合各特征给出正常/异常的判定结果
        
        3. 阈值设定：
        - 当预测概率超过0.5时，判定为异常；否则判定为正常
        - 实际应用中可根据需求调整阈值以平衡灵敏度和特异度
        
        4. 判定依据：
        - 染色体Z值偏离正常范围
        - 测序数据质量指标（如比对率、重复读段比例等）
        - 孕妇的BMI等生理指标
        """)

        return logic.format(feature_importance=feature_importance_text)

    def generate_comprehensive_report(
        self, metrics, file_path="染色体异常检测综合报告.txt"
    ):
        """生成综合报告"""
        with open(file_path, "w", encoding="utf-8") as f:
            f.write("======= 染色体异常检测综合报告 =======\n\n")

            f.write("\n== 染色体异常检测结果 ==\n")
            f.write("\n最佳模型性能指标：\n")
            f.write(f"准确率: {metrics['accuracy']:.4f}\n")
            f.write(f"精确率: {metrics['precision']:.4f}\n")
            f.write(f"召回率: {metrics['recall']:.4f}\n")
            f.write(f"F1分数: {metrics['f1']:.4f}\n")

            # 写入预测逻辑
            f.write("\n染色体异常判定逻辑：\n")
            f.write(self.get_prediction_logic())
            f.write("\n\n")

            f.write("======= 报告结束 =======")

        print(f"\n综合报告已保存至 '{file_path}'")


# 主函数
if __name__ == "__main__":
    # 创建异常检测器实例
    detector = FetalAnomalyDetectorBinary()

    # 加载数据
    print("开始加载数据...")
    data = detector.load_data("e:/work/数模/2025CUMCM/data/附件.xlsx")

    if data is not None and len(data) > 0:
        # 数据预处理
        print("\n开始数据预处理...")
        processed_data = detector.preprocess_data(data)

        print("\n开始比较不同的采样策略...")
        sampling_results = detector.compare_sampling_strategies(processed_data)

        # 根据比较结果选择最佳策略重新训练模型
        best_strategy = max(
            [s for s in sampling_results if "error" not in sampling_results[s]],
            key=lambda s: sampling_results[s]["metrics"]["f1"],
            default="smote",
        )

        print(f"\n根据F1分数，最佳采样策略是: {best_strategy}")
        print("\n使用最佳采样策略重新训练最终模型...")
        X_test, y_test, best_model, y_pred, y_pred_proba, metrics, model_results = (
            detector.train_model(processed_data, sampling_strategy=best_strategy)
        )

        # 绘制混淆矩阵
        print("\n开始绘制混淆矩阵...")
        detector.plot_confusion_matrix(y_test, y_pred)

        # 绘制ROC曲线
        print("开始绘制ROC曲线...")
        detector.plot_roc_curve(y_test, y_pred_proba)

        # 绘制模型性能比较图
        print("开始绘制模型性能比较图...")
        detector.plot_model_performance_comparison(model_results)

        # 绘制特征重要性图
        print("开始绘制特征重要性图...")
        detector.plot_feature_importance(best_model, X_test)

        # 生成综合报告
        print("\n开始生成综合报告...")
        detector.generate_comprehensive_report(metrics)

        # 保存模型
        detector.save_model()

        print("\n染色体异常检测二分类模型训练完成！")
    else:
        print("没有足够的数据进行模型训练。")
