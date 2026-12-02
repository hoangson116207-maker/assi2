import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler

# 1. TẠO ĐẶC TRƯNG MỚI (FEATURE ENGINEERING) TỪ DỮ LIỆU ĐÃ LÀM SẠCH
if "df" not in globals():
    df = sns.load_dataset("titanic")[
        ["survived", "pclass", "age", "sibsp", "parch", "fare", "sex", "embarked"]
    ].copy()
    df["age"] = df["age"].fillna(df["age"].median())
    df["fare"] = df["fare"].fillna(df["fare"].median())
    df["embarked"] = df["embarked"].fillna(df["embarked"].mode()[0])

    q1 = df["fare"].quantile(0.25)
    q3 = df["fare"].quantile(0.75)
    iqr = q3 - q1
    df["fare"] = np.clip(df["fare"], q1 - 1.5 * iqr, q3 + 1.5 * iqr)

# Tạo baseline giống Giai đoạn 1 để GD2 có thể chạy độc lập.
df_base_encoded = pd.get_dummies(df, columns=["sex", "embarked"], drop_first=True)
X_base = df_base_encoded.drop(columns=["survived"])
y_base = df_base_encoded["survived"]
X_train_base, X_test_base, y_train_base, y_test = train_test_split(
    X_base, y_base, test_size=0.2, random_state=42, stratify=y_base
)

scaler_base = StandardScaler()
X_train_base_scaled = scaler_base.fit_transform(X_train_base)
X_test_base_scaled = scaler_base.transform(X_test_base)
baseline_model = LogisticRegression(max_iter=1000, random_state=42)
baseline_model.fit(X_train_base_scaled, y_train_base)
y_pred_base = baseline_model.predict(X_test_base_scaled)

df_fe = df.copy()
df_fe["family_size"] = df_fe["sibsp"] + df_fe["parch"] + 1
df_fe["is_alone"] = (df_fe["family_size"] == 1).astype(int)

df_fe_encoded = pd.get_dummies(df_fe, columns=["sex", "embarked"], drop_first=True)
X_fe = df_fe_encoded.drop(columns=["survived"])
y_fe = df_fe_encoded["survived"]

X_train_fe, X_test_fe, y_train_fe, y_test_fe = train_test_split(
    X_fe, y_fe, test_size=0.2, random_state=42, stratify=y_fe
)

# 2. HUẤN LUYỆN MÔ HÌNH NÂNG CAO + TUNING (RANDOM FOREST + GRIDSEARCHCV)
param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [4, 6, 8, None],
    "min_samples_split": [2, 5],
}

rf_base = RandomForestClassifier(random_state=42)
grid_search = GridSearchCV(
    estimator=rf_base,
    param_grid=param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1,
)
grid_search.fit(X_train_fe, y_train_fe)

best_rf = grid_search.best_estimator_
y_pred_rf = best_rf.predict(X_test_fe)

print("Best hyperparameters:", grid_search.best_params_)
print("\n[Giai đoạn 2 - Tuned Random Forest] Classification Report:")
print(classification_report(y_test_fe, y_pred_rf, target_names=["Not Survived", "Survived"]))

# 3. SO SÁNH GIAI ĐOẠN 1 VS GIAI ĐOẠN 2 & TRỰC QUAN HÓA
metrics_df = pd.DataFrame({
    "Metric": ["Accuracy", "Precision", "Recall", "F1-Score"],
    "Giai đoạn 1 (Logistic Regression)": [
        accuracy_score(y_test, y_pred_base),
        precision_score(y_test, y_pred_base),
        recall_score(y_test, y_pred_base),
        f1_score(y_test, y_pred_base),
    ],
    "Giai đoạn 2 (Tuned Random Forest)": [
        accuracy_score(y_test_fe, y_pred_rf),
        precision_score(y_test_fe, y_pred_rf),
        recall_score(y_test_fe, y_pred_rf),
        f1_score(y_test_fe, y_pred_rf),
    ],
})
print("\nBảng so sánh hiệu năng:\n", metrics_df.round(4))

# Vẽ biểu đồ so sánh các chỉ số đánh giá và độ quan trọng đặc trưng
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

metrics_melted = metrics_df.melt(id_vars="Metric", var_name="Model", value_name="Score")
sns.barplot(data=metrics_melted, x="Metric", y="Score", hue="Model", ax=axes[0])
axes[0].set_ylim(0, 1.05)
axes[0].set_title("So sánh Giai đoạn 1 vs Giai đoạn 2")

importances = pd.Series(best_rf.feature_importances_, index=X_fe.columns).sort_values(ascending=True)
importances.plot(kind="barh", ax=axes[1], color="teal")
axes[1].set_title("Mức độ quan trọng đặc trưng (Random Forest)")
axes[1].set_xlabel("Feature Importance")

plt.tight_layout()
plt.show()