import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 1. CHỌN VÀ KHÁM PHÁ DỮ LIỆU
df = sns.load_dataset("titanic")

# Chọn các cột đặc trưng chính và nhãn mục tiêu 'survived'
cols = ["survived", "pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]
df = df[cols].copy()

print("Shape (số dòng, số cột):", df.shape)
print("\nInfo:")
print(df.info())
print("\nDescribe (thống kê mô tả):")
print(df.describe(include="all"))

# 2. LÀM SẠCH DỮ LIỆU (NaN & Outliers)
# Xử lý giá trị khuyết thiếu (NaN)
df["age"] = df["age"].fillna(df["age"].median())
df["fare"] = df["fare"].fillna(df["fare"].median())
df["embarked"] = df["embarked"].fillna(df["embarked"].mode()[0])

# Xử lý ngoại lệ (Outliers) cho cột 'fare' bằng quy tắc IQR (1.5 * IQR)
Q1 = df["fare"].quantile(0.25)
Q3 = df["fare"].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR
df["fare"] = np.clip(df["fare"], lower_bound, upper_bound)

print("\nSố lượng NaN sau khi làm sạch:", df.isna().sum().to_dict())

# 3. TIỀN XỬ LÝ: MÃ HÓA, CHIA TRAIN (80%) - TEST (20%) VÀ SCALING
# Mã hóa biến phân loại (One-Hot Encoding cho sex và embarked)
df_encoded = pd.get_dummies(df, columns=["sex", "embarked"], drop_first=True)

X = df_encoded.drop(columns=["survived"])
y = df_encoded["survived"]

# Chia tập Train 80% và Test 20%
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Chuẩn hóa dữ liệu (Scaling) - fit trên Train, transform trên cả Train và Test
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. HUẤN LUYỆN MÔ HÌNH CƠ SỞ (LOGISTIC REGRESSION)
baseline_model = LogisticRegression(max_iter=1000, random_state=42)
baseline_model.fit(X_train_scaled, y_train)

# 5. ĐÁNH GIÁ BAN ĐẦU & TRỰC QUAN HÓA KẾT QUẢ
y_pred_base = baseline_model.predict(X_test_scaled)
acc_base = accuracy_score(y_test, y_pred_base)
cm_base = confusion_matrix(y_test, y_pred_base)

print(f"\n[Giai đoạn 1 - Baseline Logistic Regression] Accuracy: {acc_base:.4f}")
print("Confusion Matrix:\n", cm_base)

# Trực quan hóa Confusion Matrix và phân phối xác suất dự đoán
fig, axes = plt.subplots(1, 2, figsize=(11, 4))

disp = ConfusionMatrixDisplay(confusion_matrix=cm_base, display_labels=["Not Survived", "Survived"])
disp.plot(ax=axes[0], cmap="Blues", colorbar=False)
axes[0].set_title("Giai đoạn 1: Confusion Matrix (Baseline)")

y_prob_base = baseline_model.predict_proba(X_test_scaled)[:, 1]
axes[1].hist(y_prob_base[y_test == 0], bins=15, alpha=0.6, label="Not Survived (0)")
axes[1].hist(y_prob_base[y_test == 1], bins=15, alpha=0.6, label="Survived (1)")
axes[1].set_title("Phân phối xác suất dự đoán sống sót")
axes[1].set_xlabel("Xác suất dự đoán (Class 1)")
axes[1].set_ylabel("Số lượng mẫu")
axes[1].legend()

plt.tight_layout()
plt.show()