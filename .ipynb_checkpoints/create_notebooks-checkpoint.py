import nbformat as nbf
import os

OUTPUT_DIR = r"C:\Users\anuru\Desktop\Comparision XGB vs RF"
DATA_PATH = r"C:\Users\anuru\Downloads\Wholesale-customers-data.csv"

# ═══════════════════════════════════════════════════════════════════════════════
# HELPER
# ═══════════════════════════════════════════════════════════════════════════════

def make_nb(cells):
    nb = nbf.v4.new_notebook()
    nb.metadata.kernelspec = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    for ctype, source in cells:
        if ctype == "md":
            nb.cells.append(nbf.v4.new_markdown_cell(source))
        else:
            nb.cells.append(nbf.v4.new_code_cell(source))
    return nb


# ═══════════════════════════════════════════════════════════════════════════════
# NOTEBOOK 1 — RANDOM FOREST
# ═══════════════════════════════════════════════════════════════════════════════

rf_cells = [
    # ---------- Title ----------
    ("md", "# 🌲 Random Forest Classification — Wholesale Customers Dataset\n\n"
           "**Objective:** Predict the customer **Channel** (1 = Hotel/Restaurant/Café, 2 = Retail) "
           "using annual spending features.\n\n"
           "**Pipeline:** Data Loading → EDA → Preprocessing → Model Training → Evaluation → Save Model"),

    # ---------- Imports ----------
    ("code",
     """import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    roc_curve, auc, precision_recall_curve, f1_score
)
import joblib
import warnings
warnings.filterwarnings('ignore')

sns.set_style('whitegrid')
plt.rcParams['figure.dpi'] = 120
print("✅ Libraries loaded successfully!")
"""),

    # ---------- Load Data ----------
    ("md", "## 1. Load & Inspect Data"),
    ("code",
     f"""df = pd.read_csv(r"{DATA_PATH}")
print(f"Shape: {{df.shape}}")
print(f"\\nColumns: {{list(df.columns)}}")
df.head(10)
"""),
    ("code",
     """print("=== Data Info ===")
print(df.info())
print("\\n=== Descriptive Statistics ===")
df.describe().round(2)
"""),
    ("code",
     """print("=== Missing Values ===")
print(df.isnull().sum())
print(f"\\nTotal missing: {df.isnull().sum().sum()}")
print("\\n=== Duplicate Rows ===")
print(f"Duplicates: {df.duplicated().sum()}")
"""),

    # ---------- EDA ----------
    ("md", "## 2. Exploratory Data Analysis (EDA)"),

    # Target distribution
    ("md", "### 2.1 Target Variable Distribution"),
    ("code",
     """fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Count plot
channel_counts = df['Channel'].value_counts()
colors = ['#2ecc71', '#e74c3c']
axes[0].bar(channel_counts.index.map({1: 'Hotel/Restaurant/Café', 2: 'Retail'}),
            channel_counts.values, color=colors, edgecolor='black', linewidth=0.8)
axes[0].set_title('Channel Distribution (Count)', fontsize=14, fontweight='bold')
axes[0].set_ylabel('Count')
for i, v in enumerate(channel_counts.values):
    axes[0].text(i, v + 3, str(v), ha='center', fontweight='bold', fontsize=12)

# Pie chart
axes[1].pie(channel_counts.values,
            labels=['Hotel/Restaurant/Café (1)', 'Retail (2)'],
            autopct='%1.1f%%', colors=colors, startangle=90,
            explode=(0.05, 0.05), shadow=True, textprops={'fontsize': 11})
axes[1].set_title('Channel Distribution (%)', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.show()
"""),

    # Feature distributions
    ("md", "### 2.2 Feature Distributions"),
    ("code",
     """features = ['Fresh', 'Milk', 'Grocery', 'Frozen', 'Detergents_Paper', 'Delicassen']

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.flatten()

for i, col in enumerate(features):
    axes[i].hist(df[col], bins=30, color='#3498db', edgecolor='black', alpha=0.7)
    axes[i].axvline(df[col].mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {df[col].mean():.0f}')
    axes[i].axvline(df[col].median(), color='green', linestyle='--', linewidth=2, label=f'Median: {df[col].median():.0f}')
    axes[i].set_title(f'{col} Distribution', fontsize=13, fontweight='bold')
    axes[i].legend(fontsize=9)

plt.suptitle('Feature Distributions', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()
"""),

    # Boxplots by Channel
    ("md", "### 2.3 Boxplots by Channel"),
    ("code",
     """fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.flatten()

for i, col in enumerate(features):
    sns.boxplot(x='Channel', y=col, data=df, ax=axes[i], palette='Set2',
                hue='Channel', legend=False)
    axes[i].set_title(f'{col} by Channel', fontsize=13, fontweight='bold')
    axes[i].set_xticklabels(['Hotel/Rest/Café', 'Retail'])

plt.suptitle('Feature Distributions by Channel', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()
"""),

    # Correlation heatmap
    ("md", "### 2.4 Correlation Heatmap"),
    ("code",
     """fig, ax = plt.subplots(figsize=(10, 8))
corr = df.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdYlBu_r',
            center=0, linewidths=0.5, ax=ax, square=True,
            cbar_kws={'shrink': 0.8})
ax.set_title('Correlation Heatmap', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.show()
"""),

    # Pairplot
    ("md", "### 2.5 Pairplot (Top Features)"),
    ("code",
     """top_features = ['Fresh', 'Milk', 'Grocery', 'Detergents_Paper', 'Channel']
g = sns.pairplot(df[top_features], hue='Channel', palette='Set1',
                 diag_kind='kde', plot_kws={'alpha': 0.6, 's': 30})
g.figure.suptitle('Pairplot of Top Features by Channel', y=1.02, fontsize=16, fontweight='bold')
plt.show()
"""),

    # ---------- Preprocessing ----------
    ("md", "## 3. Data Preprocessing"),
    ("code",
     """# Separate features and target
X = df.drop('Channel', axis=1)
y = df['Channel']

# Map target: 1 -> 0 (Hotel/Restaurant/Café), 2 -> 1 (Retail)
y = y.map({1: 0, 2: 1})

print(f"Features shape: {X.shape}")
print(f"Target distribution:\\n{y.value_counts().rename({0: 'Hotel/Rest/Café', 1: 'Retail'})}")
"""),
    ("code",
     """# Train-test split (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training set: {X_train.shape[0]} samples")
print(f"Testing set:  {X_test.shape[0]} samples")

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\\n✅ Data preprocessed and split!")
"""),

    # ---------- Model Training ----------
    ("md", "## 4. Random Forest Model Training"),
    ("md", "### 4.1 Baseline Model"),
    ("code",
     """# Baseline Random Forest
rf_base = RandomForestClassifier(n_estimators=100, random_state=42)
rf_base.fit(X_train_scaled, y_train)

y_pred_base = rf_base.predict(X_test_scaled)
base_accuracy = accuracy_score(y_test, y_pred_base)
print(f"Baseline Random Forest Accuracy: {base_accuracy:.4f}")
print(f"\\n{classification_report(y_test, y_pred_base, target_names=['Hotel/Rest/Café', 'Retail'])}")
"""),

    ("md", "### 4.2 Hyperparameter Tuning (GridSearchCV)"),
    ("code",
     """param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [5, 10, 15, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'max_features': ['sqrt', 'log2']
}

grid_search = GridSearchCV(
    RandomForestClassifier(random_state=42),
    param_grid,
    cv=5,
    scoring='f1_weighted',
    n_jobs=-1,
    verbose=1
)

grid_search.fit(X_train_scaled, y_train)

print(f"\\n✅ Best Parameters: {grid_search.best_params_}")
print(f"Best CV F1 Score: {grid_search.best_score_:.4f}")
"""),

    ("code",
     """# Best model
rf_best = grid_search.best_estimator_
y_pred = rf_best.predict(X_test_scaled)
y_pred_proba = rf_best.predict_proba(X_test_scaled)[:, 1]

best_accuracy = accuracy_score(y_test, y_pred)
print(f"Tuned Random Forest Accuracy: {best_accuracy:.4f}")
print(f"\\n{classification_report(y_test, y_pred, target_names=['Hotel/Rest/Café', 'Retail'])}")
"""),

    # ---------- Cross Validation ----------
    ("md", "### 4.3 Cross-Validation Scores"),
    ("code",
     """cv_scores = cross_val_score(rf_best, X_train_scaled, y_train, cv=10, scoring='accuracy')

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.bar(range(1, 11), cv_scores, color='#2ecc71', edgecolor='black', alpha=0.8)
ax.axhline(y=cv_scores.mean(), color='red', linestyle='--', linewidth=2,
           label=f'Mean: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}')
ax.set_xlabel('Fold', fontsize=12)
ax.set_ylabel('Accuracy', fontsize=12)
ax.set_title('10-Fold Cross-Validation Scores — Random Forest', fontsize=14, fontweight='bold')
ax.set_xticks(range(1, 11))
ax.legend(fontsize=12)
ax.set_ylim(0.7, 1.05)

for bar, score in zip(bars, cv_scores):
    ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.005,
            f'{score:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

plt.tight_layout()
plt.show()

print(f"Mean CV Accuracy: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
"""),

    # ---------- Evaluation Visuals ----------
    ("md", "## 5. Model Evaluation & Visualizations"),

    # Confusion Matrix
    ("md", "### 5.1 Confusion Matrix"),
    ("code",
     """fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Raw counts
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
            xticklabels=['Hotel/Rest/Café', 'Retail'],
            yticklabels=['Hotel/Rest/Café', 'Retail'],
            linewidths=1, linecolor='black')
axes[0].set_title('Confusion Matrix (Counts)', fontsize=14, fontweight='bold')
axes[0].set_ylabel('Actual')
axes[0].set_xlabel('Predicted')

# Normalized
cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
sns.heatmap(cm_norm, annot=True, fmt='.2%', cmap='Greens', ax=axes[1],
            xticklabels=['Hotel/Rest/Café', 'Retail'],
            yticklabels=['Hotel/Rest/Café', 'Retail'],
            linewidths=1, linecolor='black')
axes[1].set_title('Confusion Matrix (Normalized)', fontsize=14, fontweight='bold')
axes[1].set_ylabel('Actual')
axes[1].set_xlabel('Predicted')

plt.suptitle('Random Forest — Confusion Matrix', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()
"""),

    # ROC Curve
    ("md", "### 5.2 ROC Curve"),
    ("code",
     """fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
roc_auc = auc(fpr, tpr)

fig, ax = plt.subplots(figsize=(8, 6))
ax.plot(fpr, tpr, color='#e74c3c', linewidth=2.5, label=f'Random Forest (AUC = {roc_auc:.4f})')
ax.plot([0, 1], [0, 1], 'k--', linewidth=1.5, alpha=0.5, label='Random Baseline')
ax.fill_between(fpr, tpr, alpha=0.15, color='#e74c3c')
ax.set_xlabel('False Positive Rate', fontsize=13)
ax.set_ylabel('True Positive Rate', fontsize=13)
ax.set_title('ROC Curve — Random Forest', fontsize=15, fontweight='bold')
ax.legend(fontsize=12, loc='lower right')
ax.set_xlim([-0.01, 1.01])
ax.set_ylim([-0.01, 1.05])
plt.tight_layout()
plt.show()

print(f"AUC-ROC Score: {roc_auc:.4f}")
"""),

    # Precision-Recall Curve
    ("md", "### 5.3 Precision-Recall Curve"),
    ("code",
     """precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)

fig, ax = plt.subplots(figsize=(8, 6))
ax.plot(recall, precision, color='#9b59b6', linewidth=2.5, label='Random Forest')
ax.fill_between(recall, precision, alpha=0.15, color='#9b59b6')
ax.set_xlabel('Recall', fontsize=13)
ax.set_ylabel('Precision', fontsize=13)
ax.set_title('Precision-Recall Curve — Random Forest', fontsize=15, fontweight='bold')
ax.legend(fontsize=12)
plt.tight_layout()
plt.show()
"""),

    # Feature Importance
    ("md", "### 5.4 Feature Importance"),
    ("code",
     """importances = rf_best.feature_importances_
feature_names = X.columns
indices = np.argsort(importances)[::-1]

fig, ax = plt.subplots(figsize=(10, 6))
colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(feature_names)))
bars = ax.barh(range(len(feature_names)), importances[indices[::-1]],
               color=colors, edgecolor='black', linewidth=0.5)
ax.set_yticks(range(len(feature_names)))
ax.set_yticklabels(feature_names[indices[::-1]], fontsize=12)
ax.set_xlabel('Importance', fontsize=13)
ax.set_title('Feature Importance — Random Forest', fontsize=15, fontweight='bold')

for i, (bar, imp) in enumerate(zip(bars, importances[indices[::-1]])):
    ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height()/2,
            f'{imp:.4f}', va='center', fontsize=10, fontweight='bold')

plt.tight_layout()
plt.show()

print("\\nFeature Importance Ranking:")
for i, idx in enumerate(indices):
    print(f"  {i+1}. {feature_names[idx]}: {importances[idx]:.4f}")
"""),

    # ---------- Summary ----------
    ("md", "## 6. Model Summary"),
    ("code",
     """print("=" * 60)
print("       RANDOM FOREST MODEL — SUMMARY")
print("=" * 60)
print(f"  Best Parameters:      {grid_search.best_params_}")
print(f"  Test Accuracy:        {best_accuracy:.4f}")
print(f"  AUC-ROC Score:        {roc_auc:.4f}")
print(f"  CV Accuracy (Mean):   {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
print(f"  F1 Score (Weighted):  {f1_score(y_test, y_pred, average='weighted'):.4f}")
print("=" * 60)
"""),

    # ---------- Save Model ----------
    ("md", "## 7. Save Model"),
    ("code",
     f"""import os

save_dir = r"{OUTPUT_DIR}"
os.makedirs(save_dir, exist_ok=True)

model_path = os.path.join(save_dir, "random_forest_model.pkl")
scaler_path = os.path.join(save_dir, "rf_scaler.pkl")

joblib.dump(rf_best, model_path)
joblib.dump(scaler, scaler_path)

print(f"✅ Model saved to: {{model_path}}")
print(f"✅ Scaler saved to: {{scaler_path}}")
print(f"\\nModel file size: {{os.path.getsize(model_path) / 1024:.1f}} KB")
"""),
]


# ═══════════════════════════════════════════════════════════════════════════════
# NOTEBOOK 2 — XGBOOST
# ═══════════════════════════════════════════════════════════════════════════════

xgb_cells = [
    # ---------- Title ----------
    ("md", "# 🚀 XGBoost Classification — Wholesale Customers Dataset\n\n"
           "**Objective:** Predict the customer **Channel** (1 = Hotel/Restaurant/Café, 2 = Retail) "
           "using annual spending features.\n\n"
           "**Pipeline:** Data Loading → EDA → Preprocessing → Model Training → Evaluation → Save Model"),

    # ---------- Imports ----------
    ("code",
     """import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    roc_curve, auc, precision_recall_curve, f1_score
)
from xgboost import XGBClassifier, plot_importance, plot_tree
import joblib
import warnings
warnings.filterwarnings('ignore')

sns.set_style('whitegrid')
plt.rcParams['figure.dpi'] = 120
print("✅ Libraries loaded successfully!")
"""),

    # ---------- Load Data ----------
    ("md", "## 1. Load & Inspect Data"),
    ("code",
     f"""df = pd.read_csv(r"{DATA_PATH}")
print(f"Shape: {{df.shape}}")
print(f"\\nColumns: {{list(df.columns)}}")
df.head(10)
"""),
    ("code",
     """print("=== Data Info ===")
print(df.info())
print("\\n=== Descriptive Statistics ===")
df.describe().round(2)
"""),
    ("code",
     """print("=== Missing Values ===")
print(df.isnull().sum())
print(f"\\nTotal missing: {df.isnull().sum().sum()}")
print("\\n=== Duplicate Rows ===")
print(f"Duplicates: {df.duplicated().sum()}")
"""),

    # ---------- EDA ----------
    ("md", "## 2. Exploratory Data Analysis (EDA)"),

    ("md", "### 2.1 Target Variable Distribution"),
    ("code",
     """fig, axes = plt.subplots(1, 2, figsize=(12, 5))

channel_counts = df['Channel'].value_counts()
colors = ['#3498db', '#f39c12']
axes[0].bar(channel_counts.index.map({1: 'Hotel/Restaurant/Café', 2: 'Retail'}),
            channel_counts.values, color=colors, edgecolor='black', linewidth=0.8)
axes[0].set_title('Channel Distribution (Count)', fontsize=14, fontweight='bold')
axes[0].set_ylabel('Count')
for i, v in enumerate(channel_counts.values):
    axes[0].text(i, v + 3, str(v), ha='center', fontweight='bold', fontsize=12)

axes[1].pie(channel_counts.values,
            labels=['Hotel/Restaurant/Café (1)', 'Retail (2)'],
            autopct='%1.1f%%', colors=colors, startangle=90,
            explode=(0.05, 0.05), shadow=True, textprops={'fontsize': 11})
axes[1].set_title('Channel Distribution (%)', fontsize=14, fontweight='bold')

plt.tight_layout()
plt.show()
"""),

    ("md", "### 2.2 Feature Distributions"),
    ("code",
     """features = ['Fresh', 'Milk', 'Grocery', 'Frozen', 'Detergents_Paper', 'Delicassen']

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.flatten()

for i, col in enumerate(features):
    axes[i].hist(df[col], bins=30, color='#f39c12', edgecolor='black', alpha=0.7)
    axes[i].axvline(df[col].mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {df[col].mean():.0f}')
    axes[i].axvline(df[col].median(), color='blue', linestyle='--', linewidth=2, label=f'Median: {df[col].median():.0f}')
    axes[i].set_title(f'{col} Distribution', fontsize=13, fontweight='bold')
    axes[i].legend(fontsize=9)

plt.suptitle('Feature Distributions', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()
"""),

    ("md", "### 2.3 Violin Plots by Channel"),
    ("code",
     """fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.flatten()

for i, col in enumerate(features):
    sns.violinplot(x='Channel', y=col, data=df, ax=axes[i], palette='Set3',
                   hue='Channel', legend=False, inner='box')
    axes[i].set_title(f'{col} by Channel', fontsize=13, fontweight='bold')
    axes[i].set_xticklabels(['Hotel/Rest/Café', 'Retail'])

plt.suptitle('Feature Distributions by Channel (Violin Plots)', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()
"""),

    ("md", "### 2.4 Correlation Heatmap"),
    ("code",
     """fig, ax = plt.subplots(figsize=(10, 8))
corr = df.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='coolwarm',
            center=0, linewidths=0.5, ax=ax, square=True,
            cbar_kws={'shrink': 0.8})
ax.set_title('Correlation Heatmap', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.show()
"""),

    ("md", "### 2.5 Pairplot (Top Features)"),
    ("code",
     """top_features = ['Fresh', 'Milk', 'Grocery', 'Detergents_Paper', 'Channel']
g = sns.pairplot(df[top_features], hue='Channel', palette='husl',
                 diag_kind='kde', plot_kws={'alpha': 0.6, 's': 30})
g.figure.suptitle('Pairplot of Top Features by Channel', y=1.02, fontsize=16, fontweight='bold')
plt.show()
"""),

    # ---------- Preprocessing ----------
    ("md", "## 3. Data Preprocessing"),
    ("code",
     """# Separate features and target
X = df.drop('Channel', axis=1)
y = df['Channel']

# Map target: 1 -> 0 (Hotel/Restaurant/Café), 2 -> 1 (Retail)
y = y.map({1: 0, 2: 1})

print(f"Features shape: {X.shape}")
print(f"Target distribution:\\n{y.value_counts().rename({0: 'Hotel/Rest/Café', 1: 'Retail'})}")
"""),
    ("code",
     """# Train-test split (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training set: {X_train.shape[0]} samples")
print(f"Testing set:  {X_test.shape[0]} samples")

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\\n✅ Data preprocessed and split!")
"""),

    # ---------- Model Training ----------
    ("md", "## 4. XGBoost Model Training"),
    ("md", "### 4.1 Baseline Model"),
    ("code",
     """# Baseline XGBoost
xgb_base = XGBClassifier(
    n_estimators=100,
    random_state=42,
    use_label_encoder=False,
    eval_metric='logloss'
)
xgb_base.fit(X_train_scaled, y_train)

y_pred_base = xgb_base.predict(X_test_scaled)
base_accuracy = accuracy_score(y_test, y_pred_base)
print(f"Baseline XGBoost Accuracy: {base_accuracy:.4f}")
print(f"\\n{classification_report(y_test, y_pred_base, target_names=['Hotel/Rest/Café', 'Retail'])}")
"""),

    ("md", "### 4.2 Hyperparameter Tuning (GridSearchCV)"),
    ("code",
     """param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [3, 5, 7, 10],
    'learning_rate': [0.01, 0.05, 0.1, 0.2],
    'subsample': [0.8, 1.0],
    'colsample_bytree': [0.8, 1.0],
    'min_child_weight': [1, 3, 5],
    'gamma': [0, 0.1, 0.2]
}

grid_search = GridSearchCV(
    XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='logloss'),
    param_grid,
    cv=5,
    scoring='f1_weighted',
    n_jobs=-1,
    verbose=1
)

grid_search.fit(X_train_scaled, y_train)

print(f"\\n✅ Best Parameters: {grid_search.best_params_}")
print(f"Best CV F1 Score: {grid_search.best_score_:.4f}")
"""),

    ("code",
     """# Best model
xgb_best = grid_search.best_estimator_
y_pred = xgb_best.predict(X_test_scaled)
y_pred_proba = xgb_best.predict_proba(X_test_scaled)[:, 1]

best_accuracy = accuracy_score(y_test, y_pred)
print(f"Tuned XGBoost Accuracy: {best_accuracy:.4f}")
print(f"\\n{classification_report(y_test, y_pred, target_names=['Hotel/Rest/Café', 'Retail'])}")
"""),

    # ---------- Learning Curve ----------
    ("md", "### 4.3 XGBoost Training History"),
    ("code",
     """# Retrain with eval set to capture learning curves
eval_set = [(X_train_scaled, y_train), (X_test_scaled, y_test)]
xgb_eval = XGBClassifier(**xgb_best.get_params())
xgb_eval.fit(X_train_scaled, y_train, eval_set=eval_set, verbose=False)

results = xgb_eval.evals_result()

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(results['validation_0']['logloss'], label='Train Loss', linewidth=2, color='#3498db')
ax.plot(results['validation_1']['logloss'], label='Test Loss', linewidth=2, color='#e74c3c')
ax.set_xlabel('Boosting Rounds', fontsize=13)
ax.set_ylabel('Log Loss', fontsize=13)
ax.set_title('XGBoost — Training vs Test Loss', fontsize=15, fontweight='bold')
ax.legend(fontsize=12)
plt.tight_layout()
plt.show()
"""),

    # ---------- Cross Validation ----------
    ("md", "### 4.4 Cross-Validation Scores"),
    ("code",
     """cv_scores = cross_val_score(xgb_best, X_train_scaled, y_train, cv=10, scoring='accuracy')

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.bar(range(1, 11), cv_scores, color='#f39c12', edgecolor='black', alpha=0.8)
ax.axhline(y=cv_scores.mean(), color='red', linestyle='--', linewidth=2,
           label=f'Mean: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}')
ax.set_xlabel('Fold', fontsize=12)
ax.set_ylabel('Accuracy', fontsize=12)
ax.set_title('10-Fold Cross-Validation Scores — XGBoost', fontsize=14, fontweight='bold')
ax.set_xticks(range(1, 11))
ax.legend(fontsize=12)
ax.set_ylim(0.7, 1.05)

for bar, score in zip(bars, cv_scores):
    ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.005,
            f'{score:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

plt.tight_layout()
plt.show()

print(f"Mean CV Accuracy: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
"""),

    # ---------- Evaluation Visuals ----------
    ("md", "## 5. Model Evaluation & Visualizations"),

    ("md", "### 5.1 Confusion Matrix"),
    ("code",
     """fig, axes = plt.subplots(1, 2, figsize=(14, 5))

cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges', ax=axes[0],
            xticklabels=['Hotel/Rest/Café', 'Retail'],
            yticklabels=['Hotel/Rest/Café', 'Retail'],
            linewidths=1, linecolor='black')
axes[0].set_title('Confusion Matrix (Counts)', fontsize=14, fontweight='bold')
axes[0].set_ylabel('Actual')
axes[0].set_xlabel('Predicted')

cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
sns.heatmap(cm_norm, annot=True, fmt='.2%', cmap='YlOrRd', ax=axes[1],
            xticklabels=['Hotel/Rest/Café', 'Retail'],
            yticklabels=['Hotel/Rest/Café', 'Retail'],
            linewidths=1, linecolor='black')
axes[1].set_title('Confusion Matrix (Normalized)', fontsize=14, fontweight='bold')
axes[1].set_ylabel('Actual')
axes[1].set_xlabel('Predicted')

plt.suptitle('XGBoost — Confusion Matrix', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()
"""),

    ("md", "### 5.2 ROC Curve"),
    ("code",
     """fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
roc_auc = auc(fpr, tpr)

fig, ax = plt.subplots(figsize=(8, 6))
ax.plot(fpr, tpr, color='#f39c12', linewidth=2.5, label=f'XGBoost (AUC = {roc_auc:.4f})')
ax.plot([0, 1], [0, 1], 'k--', linewidth=1.5, alpha=0.5, label='Random Baseline')
ax.fill_between(fpr, tpr, alpha=0.15, color='#f39c12')
ax.set_xlabel('False Positive Rate', fontsize=13)
ax.set_ylabel('True Positive Rate', fontsize=13)
ax.set_title('ROC Curve — XGBoost', fontsize=15, fontweight='bold')
ax.legend(fontsize=12, loc='lower right')
ax.set_xlim([-0.01, 1.01])
ax.set_ylim([-0.01, 1.05])
plt.tight_layout()
plt.show()

print(f"AUC-ROC Score: {roc_auc:.4f}")
"""),

    ("md", "### 5.3 Precision-Recall Curve"),
    ("code",
     """precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)

fig, ax = plt.subplots(figsize=(8, 6))
ax.plot(recall, precision, color='#1abc9c', linewidth=2.5, label='XGBoost')
ax.fill_between(recall, precision, alpha=0.15, color='#1abc9c')
ax.set_xlabel('Recall', fontsize=13)
ax.set_ylabel('Precision', fontsize=13)
ax.set_title('Precision-Recall Curve — XGBoost', fontsize=15, fontweight='bold')
ax.legend(fontsize=12)
plt.tight_layout()
plt.show()
"""),

    ("md", "### 5.4 Feature Importance (3 Types)"),
    ("code",
     """fig, axes = plt.subplots(1, 3, figsize=(22, 6))

# Weight
plot_importance(xgb_best, ax=axes[0], importance_type='weight',
                color='#3498db', title='Feature Importance (Weight)',
                xlabel='Weight', ylabel='Features')
axes[0].set_title('Weight (# times used in splits)', fontsize=12, fontweight='bold')

# Gain
plot_importance(xgb_best, ax=axes[1], importance_type='gain',
                color='#e74c3c', title='Feature Importance (Gain)',
                xlabel='Gain', ylabel='')
axes[1].set_title('Gain (avg improvement per split)', fontsize=12, fontweight='bold')

# Cover
plot_importance(xgb_best, ax=axes[2], importance_type='cover',
                color='#2ecc71', title='Feature Importance (Cover)',
                xlabel='Cover', ylabel='')
axes[2].set_title('Cover (avg # samples affected)', fontsize=12, fontweight='bold')

plt.suptitle('XGBoost — Feature Importance (3 Perspectives)', fontsize=16, fontweight='bold', y=1.02)
plt.tight_layout()
plt.show()
"""),

    # Feature importance bar (sklearn-style)
    ("md", "### 5.5 Feature Importance Bar Chart"),
    ("code",
     """importances = xgb_best.feature_importances_
feature_names = X.columns
indices = np.argsort(importances)[::-1]

fig, ax = plt.subplots(figsize=(10, 6))
colors = plt.cm.plasma(np.linspace(0.3, 0.9, len(feature_names)))
bars = ax.barh(range(len(feature_names)), importances[indices[::-1]],
               color=colors, edgecolor='black', linewidth=0.5)
ax.set_yticks(range(len(feature_names)))
ax.set_yticklabels(feature_names[indices[::-1]], fontsize=12)
ax.set_xlabel('Importance', fontsize=13)
ax.set_title('Feature Importance — XGBoost', fontsize=15, fontweight='bold')

for i, (bar, imp) in enumerate(zip(bars, importances[indices[::-1]])):
    ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height()/2,
            f'{imp:.4f}', va='center', fontsize=10, fontweight='bold')

plt.tight_layout()
plt.show()

print("\\nFeature Importance Ranking:")
for i, idx in enumerate(indices):
    print(f"  {i+1}. {feature_names[idx]}: {importances[idx]:.4f}")
"""),

    # Decision Tree Visualization
    ("md", "### 5.6 XGBoost Decision Tree (First Tree)"),
    ("code",
     """fig, ax = plt.subplots(figsize=(20, 10))
plot_tree(xgb_best, num_trees=0, ax=ax, rankdir='LR')
ax.set_title('XGBoost — First Decision Tree', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.show()
"""),

    # ---------- Summary ----------
    ("md", "## 6. Model Summary"),
    ("code",
     """print("=" * 60)
print("         XGBOOST MODEL — SUMMARY")
print("=" * 60)
print(f"  Best Parameters:      {grid_search.best_params_}")
print(f"  Test Accuracy:        {best_accuracy:.4f}")
print(f"  AUC-ROC Score:        {roc_auc:.4f}")
print(f"  CV Accuracy (Mean):   {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
print(f"  F1 Score (Weighted):  {f1_score(y_test, y_pred, average='weighted'):.4f}")
print("=" * 60)
"""),

    # ---------- Save Model ----------
    ("md", "## 7. Save Model"),
    ("code",
     f"""import os

save_dir = r"{OUTPUT_DIR}"
os.makedirs(save_dir, exist_ok=True)

model_path = os.path.join(save_dir, "xgboost_model.pkl")
scaler_path = os.path.join(save_dir, "xgb_scaler.pkl")

joblib.dump(xgb_best, model_path)
joblib.dump(scaler, scaler_path)

print(f"✅ Model saved to: {{model_path}}")
print(f"✅ Scaler saved to: {{scaler_path}}")
print(f"\\nModel file size: {{os.path.getsize(model_path) / 1024:.1f}} KB")
"""),
]


# ═══════════════════════════════════════════════════════════════════════════════
# BUILD & SAVE NOTEBOOKS
# ═══════════════════════════════════════════════════════════════════════════════

os.makedirs(OUTPUT_DIR, exist_ok=True)

rf_nb = make_nb(rf_cells)
xgb_nb = make_nb(xgb_cells)

rf_path = os.path.join(OUTPUT_DIR, "Random_Forest_Model.ipynb")
xgb_path = os.path.join(OUTPUT_DIR, "XGBoost_Model.ipynb")

with open(rf_path, "w", encoding="utf-8") as f:
    nbf.write(rf_nb, f)
print(f"✅ Created: {rf_path}")

with open(xgb_path, "w", encoding="utf-8") as f:
    nbf.write(xgb_nb, f)
print(f"✅ Created: {xgb_path}")

print("\n🎉 Both notebooks created successfully!")
print("Open them in Jupyter and run all cells to train models & generate visuals.")
