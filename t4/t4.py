import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve,
    auc,
    accuracy_score,
)
from sklearn.preprocessing import StandardScaler, MultiLabelBinarizer
from sklearn.pipeline import Pipeline
import warnings
import xgboost as xgb

warnings.filterwarnings("ignore")

# 设置中文字体
plt.rcParams["font.sans-serif"] = ["SimHei"]  # 用来正常显示中文标签
plt.rcParams["axes.unicode_minus"] = False  # 用来正常显示负号


class FetalAnomalyDetector:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.selected_features: list = []

    def load_data(self, file_path):
        """加载数据"""
        try:
            df = pd.read_excel(file_path, sheet_name="女胎检测数据")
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

        def aneuploid(x: str):
            "获取染色体的非整倍体，返回独热码"
            one_hot = [0, 0, 0]
            if not pd.isna(x):
                T = x.split("T")
                for i in T:
                    if i == "13":
                        one_hot[0] = 1
                    elif i == "18":
                        one_hot[1] = 1
                    elif i == "21":
                        one_hot[2] = 1
            return one_hot

        # 应用aneuploid函数生成独热码
        processed_data["target"] = processed_data["染色体的非整倍体"].apply(aneuploid)

        # 将列表格式的独热码转换为numpy数组
        processed_data["target"] = processed_data["target"].apply(lambda x: np.array(x))

        # 选择特征列
        # 基于问题描述，我们需要考虑以下特征：
        # - 21号、18号和13号染色体的Z值
        # - X染色体的Z值
        # - 各染色体的GC含量
        # - 读段数及相关比例
        # - BMI等孕妇基本信息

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
            "孕妇年龄",
            "怀孕次数",
            "生产次数",
        ]

        # 确保所有特征列都存在
        available_features = [col for col in feature_columns if col in df.columns]
        print(f"\n可用特征: {available_features}")

        # 处理可能的缺失值
        processed_data = processed_data.dropna(subset=available_features + ["target"])

        self.selected_features = available_features
        return processed_data

    def feature_engineering(self, df):
        """特征工程"""
        # 添加一些衍生特征
        if "原始读段数" in df.columns and "唯一比对的读段数" in df.columns:
            df["唯一比对率"] = df["唯一比对的读段数"] / df["原始读段数"]
            self.selected_features.append("唯一比对率")

        # 染色体异常指数 - 综合21、18、13号染色体的Z值
        if all(
            col in df.columns
            for col in ["21号染色体的Z值", "18号染色体的Z值", "13号染色体的Z值"]
        ):
            df["染色体异常指数"] = np.sqrt(
                df["21号染色体的Z值"] ** 2
                + df["18号染色体的Z值"] ** 2
                + df["13号染色体的Z值"] ** 2
            )
            self.selected_features.append("染色体异常指数")

        # BMI分类特征
        if "孕妇BMI" in df.columns:
            df["BMI分类"] = pd.cut(
                df["孕妇BMI"], bins=[0, 18.5, 24, 28, float("inf")], labels=[0, 1, 2, 3]
            )  # 偏瘦、正常、超重、肥胖
            self.selected_features.append("BMI分类")

        return df

    def train_model(self, df):
        """训练机器学习模型"""
        X = df[self.selected_features]
        y = df["target"]

        # 处理多标签分类问题 - 使用MultiLabelBinarizer
        mlb = MultiLabelBinarizer()
        y_bin = mlb.fit_transform(y.apply(lambda x: tuple(x)))  # 转换为元组后处理

        # 使用转换后的目标变量进行训练测试集划分
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_bin, test_size=0.3, random_state=42
        )

        # 定义多种模型
        models = {
            "logistic": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "classifier",
                        OneVsRestClassifier(
                            LogisticRegression(max_iter=1000, class_weight="balanced")
                        ),
                    ),
                ]
            ),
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
                    ("classifier", RandomForestClassifier(random_state=42)),
                ]
            ),
        }

        # 参数网格
        param_grids = {
            "logistic": {
                "classifier__estimator__C": [0.1, 1, 10],
                "classifier__estimator__penalty": ["l1", "l2"],
                "classifier__estimator__solver": ["liblinear"],
            },
            "xgboost": {
                "classifier__n_estimators": [100, 200],
                "classifier__max_depth": [3, 5],
                "classifier__learning_rate": [0.01, 0.1],
            },
            "random_forest": {
                "classifier__n_estimators": [50, 100],
                "classifier__max_depth": [None, 10, 20],
            },
        }

        best_models = {}
        for model_name in ["logistic", "xgboost", "random_forest"]:
            grid_search = GridSearchCV(
                models[model_name],
                param_grids[model_name],
                cv=5,
                scoring="accuracy",
                n_jobs=-1,
            )
            grid_search.fit(X_train, y_train)
            best_models[model_name] = grid_search.best_estimator_
            print(f"\n{model_name} 最佳参数:", grid_search.best_params_)

        # 模型评估比较
        print("\n模型性能对比:")
        for name, model in best_models.items():
            y_pred = model.predict(X_test)
            # 计算每个标签的准确率
            accuracies = []
            for i in range(y_test.shape[1]):
                accuracies.append(accuracy_score(y_test[:, i], y_pred[:, i]))
            avg_accuracy = np.mean(accuracies)
            print(f"\n{name} 平均准确率: {avg_accuracy:.4f}")

            # 输出分类报告
            print("分类报告:")
            # 尝试使用micro和macro平均（适用于较新版本的scikit-learn）
            try:
                print(classification_report(y_test, y_pred))
            except TypeError:
                # 如果不支持某些参数，使用基本报告
                print("注意: 当前scikit-learn版本可能不支持高级分类报告参数")
                print(classification_report(y_test, y_pred))

        self.model = best_models["xgboost"]  # 默认选择XGBoost
        self.plot_feature_importance()
        return X_test, y_test

    def plot_confusion_matrix(self, y_test, y_pred):
        """绘制混淆矩阵"""
        # 对于多标签分类，我们需要考虑每个标签的混淆矩阵
        n_labels = y_test.shape[1]

        plt.figure(figsize=(15, 10))

        # 为每个标签绘制混淆矩阵
        for i in range(n_labels):
            plt.subplot((n_labels + 1) // 2, 2, i + 1)
            cm = confusion_matrix(y_test[:, i], y_pred[:, i])
            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="Blues",
                xticklabels=["异常", "健康"],
                yticklabels=["异常", "健康"],
            )
            plt.xlabel("预测类别")
            plt.ylabel("实际类别")
            plt.title(f"染色体独热码 {i + 1} 混淆矩阵")

        plt.tight_layout()
        plt.savefig("confusion_matrices.png")
        plt.close()

    def plot_roc_curve(self, y_test, y_pred_proba):
        """绘制ROC曲线"""
        # 对于多标签分类，我们需要考虑每个标签的ROC曲线
        n_labels = y_test.shape[1]

        plt.figure(figsize=(15, 10))

        # 为每个标签绘制ROC曲线
        for i in range(n_labels):
            plt.subplot((n_labels + 1) // 2, 2, i + 1)

            # 处理不同的概率格式
            try:
                # 尝试直接获取当前标签的概率
                y_proba_label = y_pred_proba[:, i]
            except IndexError:
                # 如果失败，可能是形状不匹配，尝试其他方式
                if len(y_pred_proba.shape) == 3:
                    # 对于某些模型可能的格式 (samples, classes, probabilities)
                    y_proba_label = y_pred_proba[:, i, 1]  # 取第二类的概率
                else:
                    # 回退到默认预测
                    y_proba_label = y_pred_proba

            fpr, tpr, _ = roc_curve(y_test[:, i], y_proba_label)
            roc_auc = auc(fpr, tpr)

            plt.plot(
                fpr,
                tpr,
                color="darkorange",
                lw=2,
                label=f"ROC曲线 (面积 = {roc_auc:.3f})",
            )
            plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel("假阳性率")
            plt.ylabel("真阳性率")
            plt.title(f"染色体独热码 {i + 1} ROC曲线")
            plt.legend(loc="lower right")

        plt.tight_layout()
        plt.savefig("roc_curves.png")
        plt.close()

    def plot_feature_importance(self):
        """绘制特征重要性"""
        if not self.model:
            raise ValueError("模型未训练或未加载模型")

        classifier = self.model.named_steps["classifier"]
        importances = None

        # 处理不同类型的分类器
        if hasattr(classifier, "feature_importances_"):
            # 适用于随机森林、XGBoost等树模型
            importances = classifier.feature_importances_
        elif hasattr(classifier, "estimators_") and hasattr(
            classifier.estimators_[0], "coef_"
        ):
            # 适用于OneVsRestClassifier包装的逻辑回归模型
            # 计算所有estimator的系数绝对值的平均值作为特征重要性
            coefs = np.array(
                [estimator.coef_[0] for estimator in classifier.estimators_]
            )
            importances = np.mean(np.abs(coefs), axis=0)
        elif hasattr(classifier, "coef_"):
            # 直接适用于逻辑回归等线性模型
            importances = np.abs(classifier.coef_[0])

        if importances is not None:
            indices = np.argsort(importances)[::-1]

            plt.figure(figsize=(10, 8))
            plt.title("特征重要性排序")
            plt.bar(range(len(indices)), importances[indices], align="center")
            plt.xticks(
                range(len(indices)),
                [self.selected_features[i] for i in indices],
                rotation=90,
            )
            plt.xlim([-1, len(indices)])
            plt.tight_layout()
            plt.savefig("feature_importance.png")
            plt.close()

            # 打印特征重要性排序
            print("\n特征重要性排序:")
            for i, idx in enumerate(indices):
                print(f"{i + 1}. {self.selected_features[idx]}: {importances[idx]:.4f}")
        else:
            print("\n当前模型不支持特征重要性计算")

    def get_prediction_logic(self):
        """获取预测逻辑和判定方法"""
        logic = """
        女胎异常判定方法总结：
        
        1. 关键特征分析：
        - 基于我们的模型，以下特征对判定女胎异常最为重要：
        {feature_importance}
        
        2. 判定流程：
        - 收集孕妇的BMI、染色体Z值、GC含量、读段数等关键指标
        - 通过标准化处理后输入到XGBoost模型中
        - 模型综合各特征给出健康/异常的判定结果
        
        3. 阈值设定：
        - 当预测概率超过0.5时，判定为健康；否则判定为异常
        - 实际应用中可根据需求调整阈值以平衡灵敏度和特异度
        
        4. 判定依据：
        - 21号、18号和13号染色体的Z值偏离正常范围
        - X染色体的异常情况
        - 测序数据质量指标（如比对率、重复读段比例等）
        - 孕妇的BMI等生理指标
        """
        if not self.model:
            raise ValueError("模型未训练或未加载模型")
        # 获取特征重要性信息
        feature_importance_text = ""
        classifier = self.model.named_steps["classifier"]

        if hasattr(classifier, "feature_importances_"):
            importances = classifier.feature_importances_
            indices = np.argsort(importances)[::-1]
            for i, idx in enumerate(indices[:10]):  # 只显示前10个重要特征
                feature_importance_text += (
                    f"   - {self.selected_features[idx]}: {importances[idx]:.4f}\n"
                )
        elif hasattr(classifier, "estimators_") and hasattr(
            classifier.estimators_[0], "coef_"
        ):
            # 适用于OneVsRestClassifier包装的逻辑回归模型
            coefs = np.array(
                [estimator.coef_[0] for estimator in classifier.estimators_]
            )
            importances = np.mean(np.abs(coefs), axis=0)
            indices = np.argsort(importances)[::-1]
            for i, idx in enumerate(indices[:10]):  # 只显示前10个重要特征
                feature_importance_text += (
                    f"   - {self.selected_features[idx]}: {importances[idx]:.4f}\n"
                )

        return logic.format(feature_importance=feature_importance_text)

    def save_model(self, file_path="fetal_anomaly_model.pkl"):
        """保存模型"""
        import joblib

        joblib.dump(
            {"model": self.model, "selected_features": self.selected_features},
            file_path,
        )
        print(f"\n模型已保存至 {file_path}")


# 主函数
if __name__ == "__main__":
    # 创建异常检测器实例
    detector = FetalAnomalyDetector()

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

        # 训练模型
        print("\n开始训练模型...")
        X_test, y_test = detector.train_model(engineered_data)

        # 生成预测结果用于可视化
        y_pred = detector.model.predict(X_test)

        # 对于多标签分类，需要获取每个类别的概率
        if hasattr(detector.model.named_steps["classifier"], "predict_proba"):
            y_pred_proba = detector.model.predict_proba(X_test)
            # 确保概率格式正确
            if isinstance(y_pred_proba, list):
                y_pred_proba = np.array(y_pred_proba)
            # 对于XGBoost等模型，可能需要特殊处理概率格式
            if len(y_pred_proba.shape) == 3:
                y_pred_proba = y_pred_proba[:, :, 1]  # 取第二类的概率

        # 绘制混淆矩阵和ROC曲线
        detector.plot_confusion_matrix(y_test, y_pred)
        detector.plot_roc_curve(y_test, y_pred_proba)

        # 输出判定方法
        print("\n女胎异常判定方法:")
        print(detector.get_prediction_logic())

        # 保存模型
        detector.save_model()

        print("\n女胎异常判定模型训练完成！")
    else:
        print("没有足够的数据进行模型训练。")
