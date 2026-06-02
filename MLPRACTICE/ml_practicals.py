# ============================================================
# ML & Data Science Practical Programs
# ============================================================

# ============================================================
# 1. Preprocessing Pipeline using Pipeline and ColumnTransformer
# ============================================================
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
import pandas as pd
import numpy as np

print("=" * 50)
print("1. Preprocessing Pipeline")
print("=" * 50)

data = pd.DataFrame({
    'age': [25, 30, np.nan, 22, 35],
    'salary': [50000, 60000, 55000, np.nan, 70000],
    'city': ['Mumbai', 'Pune', 'Mumbai', 'Delhi', np.nan]
})

numeric_features = ['age', 'salary']
categorical_features = ['city']

numeric_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())
])

categorical_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer([
    ('num', numeric_pipeline, numeric_features),
    ('cat', categorical_pipeline, categorical_features)
])

result = preprocessor.fit_transform(data)
print("Transformed Data Shape:", result.shape)
print("Transformed Data:\n", result)


# ============================================================
# 2. ColumnTransformer for Mixed Data Types
# ============================================================
print("\n" + "=" * 50)
print("2. ColumnTransformer for Mixed Data Types")
print("=" * 50)

from sklearn.preprocessing import LabelEncoder

df = pd.DataFrame({
    'name': ['Alice', 'Bob', 'Charlie', 'David'],
    'age': [25, 30, 35, 28],
    'gender': ['F', 'M', 'M', 'M'],
    'score': [85.5, 90.0, 78.3, 88.0]
})

num_cols = ['age', 'score']
cat_cols = ['gender']

ct = ColumnTransformer([
    ('scale', StandardScaler(), num_cols),
    ('encode', OneHotEncoder(), cat_cols)
])

output = ct.fit_transform(df[num_cols + cat_cols])
print("Mixed Data Shape:", output.shape)
print("Mixed Transformed Data:\n", output)


# ============================================================
# 3. Remove Outliers using IQR Method
# ============================================================
print("\n" + "=" * 50)
print("3. Remove Outliers using IQR")
print("=" * 50)

data_iqr = pd.DataFrame({'values': [10, 12, 14, 15, 100, 13, 11, 200, 14, 12]})

Q1 = data_iqr['values'].quantile(0.25)
Q3 = data_iqr['values'].quantile(0.75)
IQR = Q3 - Q1

lower = Q1 - 1.5 * IQR
upper = Q3 + 1.5 * IQR

cleaned = data_iqr[(data_iqr['values'] >= lower) & (data_iqr['values'] <= upper)]
print(f"Q1={Q1}, Q3={Q3}, IQR={IQR}")
print(f"Lower Bound: {lower}, Upper Bound: {upper}")
print("Original:\n", data_iqr['values'].values)
print("After Removing Outliers:\n", cleaned['values'].values)


# ============================================================
# 4. Read CSV and Display First 5 Rows
# ============================================================
print("\n" + "=" * 50)
print("4. Read CSV File")
print("=" * 50)

from sklearn.datasets import load_iris
import io

iris = load_iris()
df_iris = pd.DataFrame(iris.data, columns=iris.feature_names)
df_iris['target'] = iris.target

csv_buffer = io.StringIO()
df_iris.to_csv(csv_buffer, index=False)
csv_buffer.seek(0)

df_csv = pd.read_csv(csv_buffer)
print("First 5 rows of CSV:")
print(df_csv.head())


# ============================================================
# 5 & 6. Read XML File and Extract Specific Tag Values
# ============================================================
print("\n" + "=" * 50)
print("5 & 6. Read XML and Extract Tags")
print("=" * 50)

import xml.etree.ElementTree as ET

xml_data = """<?xml version="1.0"?>
<students>
    <student>
        <name>Avdhut</name>
        <marks>85</marks>
        <grade>A</grade>
    </student>
    <student>
        <name>Sneha</name>
        <marks>90</marks>
        <grade>A+</grade>
    </student>
    <student>
        <name>Rahul</name>
        <marks>72</marks>
        <grade>B</grade>
    </student>
</students>"""

root = ET.fromstring(xml_data)
print("Extracted XML Tag Values:")
for student in root.findall('student'):
    name = student.find('name').text
    marks = student.find('marks').text
    grade = student.find('grade').text
    print(f"  Name: {name}, Marks: {marks}, Grade: {grade}")


# ============================================================
# 7. Read data.txt, data.csv, data.json, data.xml
# ============================================================
print("\n" + "=" * 50)
print("7. Read Multiple File Types")
print("=" * 50)

import json, tempfile, os

# --- data.txt ---
txt_content = "Name: Avdhut\nCourse: Diploma Engineering\nYear: Second"
txt_path = tempfile.mktemp(suffix='.txt')
with open(txt_path, 'w') as f:
    f.write(txt_content)
with open(txt_path, 'r') as f:
    print("data.txt:\n", f.read())

# --- data.csv ---
csv_path = tempfile.mktemp(suffix='.csv')
csv_df = pd.DataFrame({'name': ['Alice', 'Bob'], 'age': [25, 30]})
csv_df.to_csv(csv_path, index=False)
print("\ndata.csv:")
print(pd.read_csv(csv_path))

# --- data.json ---
json_path = tempfile.mktemp(suffix='.json')
json_data = {"students": [{"name": "Alice", "score": 85}, {"name": "Bob", "score": 90}]}
with open(json_path, 'w') as f:
    json.dump(json_data, f)
with open(json_path, 'r') as f:
    print("\ndata.json:", json.load(f))

# --- data.xml ---
xml_path = tempfile.mktemp(suffix='.xml')
with open(xml_path, 'w') as f:
    f.write(xml_data)
tree = ET.parse(xml_path)
root_xml = tree.getroot()
print("\ndata.xml summary:")
for s in root_xml.findall('student'):
    print(f"  {s.find('name').text} - {s.find('marks').text}")

for p in [txt_path, csv_path, json_path, xml_path]:
    os.remove(p)


# ============================================================
# 8. Decision Tree Model
# ============================================================
print("\n" + "=" * 50)
print("8. Decision Tree")
print("=" * 50)

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.datasets import load_iris

X, y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train, y_train)
y_pred = dt.predict(X_test)
print("Decision Tree Accuracy:", accuracy_score(y_test, y_pred))


# ============================================================
# 9. K-Nearest Neighbor Model
# ============================================================
print("\n" + "=" * 50)
print("9. K-Nearest Neighbor")
print("=" * 50)

from sklearn.neighbors import KNeighborsClassifier

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
y_pred_knn = knn.predict(X_test)
print("KNN Accuracy:", accuracy_score(y_test, y_pred_knn))


# ============================================================
# 10. Evaluate Classification Performance
# ============================================================
print("\n" + "=" * 50)
print("10. Classification Performance Metrics")
print("=" * 50)

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

print("Accuracy :", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred, average='weighted'))
print("Recall   :", recall_score(y_test, y_pred, average='weighted'))
print("F1 Score :", f1_score(y_test, y_pred, average='weighted'))


# ============================================================
# 11. Linear Regression
# ============================================================
print("\n" + "=" * 50)
print("11. Linear Regression")
print("=" * 50)

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.datasets import load_diabetes

X_lr, y_lr = load_diabetes(return_X_y=True)
X_train_lr, X_test_lr, y_train_lr, y_test_lr = train_test_split(X_lr, y_lr, test_size=0.2, random_state=42)

lr = LinearRegression()
lr.fit(X_train_lr, y_train_lr)
y_pred_lr = lr.predict(X_test_lr)
print("MSE:", mean_squared_error(y_test_lr, y_pred_lr))
print("R2 Score:", r2_score(y_test_lr, y_pred_lr))


# ============================================================
# 12. Logistic Regression
# ============================================================
print("\n" + "=" * 50)
print("12. Logistic Regression")
print("=" * 50)

from sklearn.linear_model import LogisticRegression

# Use binary classification (0 vs 1)
X_bin = X[y != 2]
y_bin = y[y != 2]
X_tr, X_te, y_tr, y_te = train_test_split(X_bin, y_bin, test_size=0.2, random_state=42)

log_reg = LogisticRegression(max_iter=200)
log_reg.fit(X_tr, y_tr)
print("Logistic Regression Accuracy:", log_reg.score(X_te, y_te))


# ============================================================
# 13. Ridge Regression
# ============================================================
print("\n" + "=" * 50)
print("13. Ridge Regression")
print("=" * 50)

from sklearn.linear_model import Ridge

ridge = Ridge(alpha=1.0)
ridge.fit(X_train_lr, y_train_lr)
y_pred_ridge = ridge.predict(X_test_lr)
print("Ridge MSE:", mean_squared_error(y_test_lr, y_pred_ridge))
print("Ridge R2 Score:", r2_score(y_test_lr, y_pred_ridge))


# ============================================================
# 14. Clustering to Find Patterns (Matplotlib/Seaborn)
# ============================================================
print("\n" + "=" * 50)
print("14. Clustering with Visualization")
print("=" * 50)

from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

X_cl, _ = make_blobs(n_samples=300, centers=3, cluster_std=0.8, random_state=42)
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
labels = kmeans.fit_predict(X_cl)

plt.figure(figsize=(7, 5))
sns.scatterplot(x=X_cl[:, 0], y=X_cl[:, 1], hue=labels, palette='Set1', s=60)
plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1],
            s=200, c='black', marker='X', label='Centroids')
plt.title("Clustering - Patterns in Data")
plt.legend()
plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/14_clustering.png', dpi=120)
plt.close()
print("Plot saved: 14_clustering.png")


# ============================================================
# 15. K-Means Clustering with Visualization
# ============================================================
print("\n" + "=" * 50)
print("15. K-Means Clustering")
print("=" * 50)

inertia = []
k_range = range(1, 9)
for k in k_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_cl)
    inertia.append(km.inertia_)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

km3 = KMeans(n_clusters=3, random_state=42, n_init=10)
labels3 = km3.fit_predict(X_cl)
axes[0].scatter(X_cl[:, 0], X_cl[:, 1], c=labels3, cmap='viridis', s=50)
axes[0].scatter(km3.cluster_centers_[:, 0], km3.cluster_centers_[:, 1],
                s=200, c='red', marker='X')
axes[0].set_title("K-Means (k=3)")

axes[1].plot(k_range, inertia, 'bo-')
axes[1].set_title("Elbow Method")
axes[1].set_xlabel("k")
axes[1].set_ylabel("Inertia")

plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/15_kmeans.png', dpi=120)
plt.close()
print("Plot saved: 15_kmeans.png")


# ============================================================
# 16. Feature Importance
# ============================================================
print("\n" + "=" * 50)
print("16. Feature Importance")
print("=" * 50)

from sklearn.ensemble import RandomForestClassifier

rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

importance = rf.feature_importances_
feature_names = load_iris().feature_names

plt.figure(figsize=(7, 4))
sns.barplot(x=importance, y=feature_names, palette='Blues_d')
plt.title("Feature Importance (Random Forest)")
plt.xlabel("Importance Score")
plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/16_feature_importance.png', dpi=120)
plt.close()

for name, imp in sorted(zip(feature_names, importance), key=lambda x: -x[1]):
    print(f"  {name}: {imp:.4f}")
print("Plot saved: 16_feature_importance.png")


# ============================================================
# 17. KNN with k=1, 3, 5
# ============================================================
print("\n" + "=" * 50)
print("17. KNN with k = 1, 3, 5")
print("=" * 50)

for k in [1, 3, 5]:
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    print(f"  k={k} -> Accuracy: {acc:.4f}")


# ============================================================
# 20. SVM with Linear, Polynomial, RBF Kernels
# ============================================================
print("\n" + "=" * 50)
print("20. SVM Kernel Comparison")
print("=" * 50)

from sklearn.svm import SVC

for kernel in ['linear', 'poly', 'rbf']:
    svm = SVC(kernel=kernel, random_state=42)
    svm.fit(X_train, y_train)
    acc = accuracy_score(y_test, svm.predict(X_test))
    print(f"  Kernel: {kernel:8s} -> Accuracy: {acc:.4f}")


# ============================================================
# 21. Logistic Regression - Pass/Fail Prediction
# ============================================================
print("\n" + "=" * 50)
print("21. Logistic Regression - Pass/Fail")
print("=" * 50)

np.random.seed(42)
n = 200
marks = np.random.randint(30, 100, n)
hours = np.random.uniform(1, 10, n)
result = ((marks + hours * 5) >= 75).astype(int)

df_pf = pd.DataFrame({'marks': marks, 'hours': hours, 'result': result})
X_pf = df_pf[['marks', 'hours']]
y_pf = df_pf['result']

X_tr_pf, X_te_pf, y_tr_pf, y_te_pf = train_test_split(X_pf, y_pf, test_size=0.2, random_state=42)

model_pf = LogisticRegression()
model_pf.fit(X_tr_pf, y_tr_pf)
print("Pass/Fail Accuracy:", model_pf.score(X_te_pf, y_te_pf))

sample = pd.DataFrame({'marks': [65], 'hours': [5.0]})
pred = model_pf.predict(sample)
print("Prediction for marks=65, hours=5:", "Pass" if pred[0] == 1 else "Fail")


# ============================================================
# 22. PCA for Dimensionality Reduction
# ============================================================
print("\n" + "=" * 50)
print("22. PCA for Dimensionality Reduction")
print("=" * 50)

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

scaler_pca = StandardScaler()
X_scaled = scaler_pca.fit_transform(X)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
print("Explained Variance Ratio:", pca.explained_variance_ratio_)
print("Total Variance Explained:", sum(pca.explained_variance_ratio_))

plt.figure(figsize=(7, 5))
scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap='Set1', s=50)
plt.colorbar(scatter, label='Class')
plt.title("PCA - 2D Projection of Iris")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/22_pca.png', dpi=120)
plt.close()

knn_pca = KNeighborsClassifier(n_neighbors=5)
X_tr_pca, X_te_pca, y_tr_pca, y_te_pca = train_test_split(X_pca, y, test_size=0.2, random_state=42)
knn_pca.fit(X_tr_pca, y_tr_pca)
print("KNN Accuracy after PCA:", knn_pca.score(X_te_pca, y_te_pca))
print("Plot saved: 22_pca.png")


# ============================================================
# 23. Decision Tree for Medical Diagnosis
# ============================================================
print("\n" + "=" * 50)
print("23. Medical Diagnosis Decision Tree")
print("=" * 50)

from sklearn.datasets import load_breast_cancer

cancer = load_breast_cancer()
X_med, y_med = cancer.data, cancer.target
X_tr_m, X_te_m, y_tr_m, y_te_m = train_test_split(X_med, y_med, test_size=0.2, random_state=42)

dt_med = DecisionTreeClassifier(max_depth=4, random_state=42)
dt_med.fit(X_tr_m, y_tr_m)
acc_med = accuracy_score(y_te_m, dt_med.predict(X_te_m))
print("Medical Diagnosis Decision Tree Accuracy:", acc_med)
print("Classes:", cancer.target_names)


# ============================================================
# 24. Scatter Plot - LSTAT vs MEDV
# ============================================================
print("\n" + "=" * 50)
print("24. LSTAT vs MEDV Scatter Plot")
print("=" * 50)

# Simulated Boston-like dataset (Boston was removed from sklearn)
np.random.seed(0)
n_pts = 506
lstat = np.random.uniform(2, 38, n_pts)
medv = 50 - lstat * 0.9 + np.random.normal(0, 5, n_pts)
medv = np.clip(medv, 5, 50)

plt.figure(figsize=(7, 5))
plt.scatter(lstat, medv, alpha=0.4, color='steelblue', edgecolors='k', s=40)
plt.title("LSTAT vs MEDV")
plt.xlabel("LSTAT (% lower status population)")
plt.ylabel("MEDV (Median Home Value $1000s)")
plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/24_lstat_medv.png', dpi=120)
plt.close()
print("Plot saved: 24_lstat_medv.png")


# ============================================================
# 25. Decision Tree / Random Forest vs Linear Regression
# ============================================================
print("\n" + "=" * 50)
print("25. Decision Tree / Random Forest vs Linear Regression")
print("=" * 50)

from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor

X_reg = lstat.reshape(-1, 1)
y_reg = medv
X_r_tr, X_r_te, y_r_tr, y_r_te = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)

models_reg = {
    'Linear Regression': LinearRegression(),
    'Decision Tree': DecisionTreeRegressor(max_depth=5, random_state=42),
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42)
}

for name, model in models_reg.items():
    model.fit(X_r_tr, y_r_tr)
    r2 = r2_score(y_r_te, model.predict(X_r_te))
    mse = mean_squared_error(y_r_te, model.predict(X_r_te))
    print(f"  {name:20s} -> R2: {r2:.4f}, MSE: {mse:.2f}")


# ============================================================
# 26. Clustering on Student Performance Dataset
# ============================================================
print("\n" + "=" * 50)
print("26. Student Performance Clustering")
print("=" * 50)

np.random.seed(10)
student_data = pd.DataFrame({
    'math_score': np.random.randint(40, 100, 150),
    'reading_score': np.random.randint(40, 100, 150),
    'writing_score': np.random.randint(40, 100, 150),
    'study_hours': np.random.uniform(1, 10, 150)
})

scaler_s = StandardScaler()
X_stu = scaler_s.fit_transform(student_data)

km_stu = KMeans(n_clusters=3, random_state=42, n_init=10)
student_data['cluster'] = km_stu.fit_predict(X_stu)

plt.figure(figsize=(7, 5))
sns.scatterplot(data=student_data, x='math_score', y='reading_score',
                hue='cluster', palette='Set2', s=60)
plt.title("Student Performance Clusters")
plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/26_student_clusters.png', dpi=120)
plt.close()

print("Cluster Sizes:\n", student_data['cluster'].value_counts())
print("Cluster Averages:\n", student_data.groupby('cluster').mean().round(2))
print("Plot saved: 26_student_clusters.png")


# ============================================================
# 27. E-Commerce User Segmentation
# ============================================================
print("\n" + "=" * 50)
print("27. E-Commerce User Segmentation")
print("=" * 50)

np.random.seed(7)
ecom = pd.DataFrame({
    'avg_order_value': np.random.uniform(100, 5000, 300),
    'purchase_frequency': np.random.randint(1, 50, 300),
    'days_since_last_purchase': np.random.randint(1, 365, 300),
    'total_spend': np.random.uniform(500, 50000, 300)
})

scaler_e = StandardScaler()
X_ec = scaler_e.fit_transform(ecom)

km_ec = KMeans(n_clusters=4, random_state=42, n_init=10)
ecom['segment'] = km_ec.fit_predict(X_ec)

segment_labels = {0: 'Occasional', 1: 'Premium', 2: 'At-Risk', 3: 'Regular'}
ecom['segment_name'] = ecom['segment'].map(segment_labels)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
sns.scatterplot(data=ecom, x='avg_order_value', y='purchase_frequency',
                hue='segment_name', palette='tab10', s=50, ax=axes[0])
axes[0].set_title("Order Value vs Purchase Frequency")

sns.scatterplot(data=ecom, x='total_spend', y='days_since_last_purchase',
                hue='segment_name', palette='tab10', s=50, ax=axes[1])
axes[1].set_title("Total Spend vs Recency")

plt.suptitle("E-Commerce User Segmentation", fontsize=14)
plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/27_ecommerce_segments.png', dpi=120)
plt.close()

print("Segment Distribution:\n", ecom['segment_name'].value_counts())
print("Segment Averages:\n", ecom.groupby('segment_name').mean(numeric_only=True).round(2))
print("Plot saved: 27_ecommerce_segments.png")

print("\n" + "=" * 50)
print("All programs completed successfully!")
print("=" * 50)
