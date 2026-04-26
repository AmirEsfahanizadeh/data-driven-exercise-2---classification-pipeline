import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder, OrdinalEncoder
from sklearn.preprocessing import StandardScaler, MinMaxScaler

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_curve, auc,
    precision_recall_curve, average_precision_score
)

# =============================================================================
# ======================= PREPROCESSING (YOUR SAME CODE) =======================
# =============================================================================

# ----------------------------
# 0) Loading dataset
# ----------------------------
file_path = "../homeworks/data-driven/tasks/student_datasets/bank_dataset_student_810904023.csv"
df = pd.read_csv(file_path)

print("\n--- Raw head ---")
print(df.head())

print("\n--- Raw shape ---")
print(df.shape)

print("\n--- Raw info ---")
print(df.info())

print("\n--- Raw numeric describe ---")
print(df.describe())

print("\n--- Raw missing values per column ---")
missing_before = df.isnull().sum()
print(missing_before)
print("Total missing:", missing_before.sum())

# ----------------------------
# 1) Missing values handling
# ----------------------------
total_missing = df.isnull().sum().sum()

if total_missing == 0:
    print("\nNo missing values found. Creating artificial missing values (5%) in a few columns...")
    rng = np.random.default_rng(42)
    cols_to_nan = [c for c in ["age", "balance", "job"] if c in df.columns]
    for col in cols_to_nan:
        idx = rng.choice(df.index, size=int(0.05 * len(df)), replace=False)
        df.loc[idx, col] = np.nan

print("\n--- Missing values after possible creation ---")
missing_mid = df.isnull().sum()
print(missing_mid)
print("Total missing:", missing_mid.sum())

numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns
categorical_cols = df.select_dtypes(include=["object", "string", "category"]).columns

for col in numeric_cols:
    if df[col].isnull().sum() > 0:
        skewness = df[col].skew()
        if abs(skewness) < 0.5:
            fill_value = df[col].mean()
            method = "MEAN"
        else:
            fill_value = df[col].median()
            method = "MEDIAN"
        df[col] = df[col].fillna(fill_value)
        print(f"Imputed numeric '{col}' using {method} (skewness={skewness:.3f})")

for col in categorical_cols:
    if df[col].isnull().sum() > 0:
        mode_value = df[col].mode(dropna=True)[0]
        df[col] = df[col].fillna(mode_value)
        print(f"Imputed categorical '{col}' using MODE ('{mode_value}')")

print("\n--- Missing values after imputation (must be all zeros) ---")
missing_after = df.isnull().sum()
print(missing_after)
print("Total missing:", missing_after.sum())

# ----------------------------
# 1.5) Drop identifier column (student_code)
# ----------------------------
if "student_code" in df.columns:
    df = df.drop(columns=["student_code"])
    print("\nDropped 'student_code' because it's an identifier (not a predictive feature).")

# ----------------------------
# 2) Encoding
# ----------------------------
le_y = LabelEncoder()
df["y"] = le_y.fit_transform(df["y"])
print("\nEncoded target 'y' with LabelEncoder. Classes:", list(le_y.classes_))

binary_cols = [c for c in ["default", "housing", "loan"] if c in df.columns]
binary_map = {"no": 0, "yes": 1}
for col in binary_cols:
    df[col] = df[col].map(binary_map).fillna(-1).astype(int)
    print(f"Encoded binary '{col}' with mapping no->0, yes->1, unknown/other->-1.")

ord_encoder = OrdinalEncoder(
    categories=[["primary", "secondary", "tertiary"]],
    handle_unknown="use_encoded_value",
    unknown_value=-1
)
df["education"] = ord_encoder.fit_transform(df[["education"]]).astype(int)
print("\nEncoded 'education' with OrdinalEncoder: primary<secondary<tertiary, unknown->-1.")

nominal_cols = [c for c in ["job", "marital", "contact", "poutcome"] if c in df.columns]
df = pd.get_dummies(df, columns=nominal_cols, drop_first=True)
print("\nOne-hot encoded nominal columns:", nominal_cols)

remaining_text = df.select_dtypes(include=["object", "string", "category"]).columns.tolist()
print("\nRemaining text columns (should be empty):", remaining_text)

# ----------------------------
# 3) Outlier checking/removal (continuous only)
# ----------------------------
def iqr_bounds(s: pd.Series):
    q1 = s.quantile(0.25)
    q3 = s.quantile(0.75)
    iqr = q3 - q1
    return q1 - 1.5 * iqr, q3 + 1.5 * iqr

def outlier_report(dataframe, column):
    low, high = iqr_bounds(dataframe[column])
    mask = (dataframe[column] < low) | (dataframe[column] > high)
    return mask.sum(), low, high

continuous_cols = [c for c in ["age", "balance", "duration", "campaign", "pdays", "previous"] if c in df.columns]

print("\n--- Outlier check (IQR) on continuous columns ---")
rows_before = len(df)
for col in continuous_cols:
    count_out, low, high = outlier_report(df, col)
    print(f"{col}: outliers={count_out}, bounds=[{low:.3f}, {high:.3f}]")

for col in continuous_cols:
    count_out, low, high = outlier_report(df, col)
    if count_out > 0:
        df = df[(df[col] >= low) & (df[col] <= high)]
        print(f"Removed outliers in '{col}'. New rows: {len(df)}")

print("\nRows before outlier removal:", rows_before)
print("Rows after outlier removal:", len(df))

for col in continuous_cols:
    plt.figure(figsize=(6, 4))
    plt.boxplot(df[col].dropna().values)
    plt.title(f"Boxplot of {col} after cleaning")
    plt.show()

# ----------------------------
# 4) Scaling
# ----------------------------
X = df.drop("y", axis=1)
y = df["y"]

scaler_standard = StandardScaler()
X_standard = pd.DataFrame(scaler_standard.fit_transform(X), columns=X.columns)

scaler_minmax = MinMaxScaler()
X_minmax = pd.DataFrame(scaler_minmax.fit_transform(X), columns=X.columns)

# =============================================================================
# ================================ EXERCISE 2 =================================
# =============================================================================

def evaluate_models_on_scaler(X_used: pd.DataFrame, y: pd.Series, scaler_label: str,
                              test_size=0.2, random_state=42, visualize=True):
    """
    Trains Decision Tree + Random Forest and evaluates on TEST using ROC and PR curves.
    Also optionally visualizes a readable tree (dt_vis) and one tree from the RF.
    """

    print(f"\n==================== {scaler_label} ====================")
    print("X shape:", X_used.shape, "| y shape:", y.shape)
    print("Class balance (y):")
    print(y.value_counts(normalize=True))

    # 1) split
    X_train, X_test, y_train, y_test = train_test_split(
        X_used, y, test_size=test_size, random_state=random_state, stratify=y
    )
    print("\nTrain:", X_train.shape, "Test:", X_test.shape)

    # 2) train models (the ones used for evaluation)
    dt = DecisionTreeClassifier(random_state=random_state)
    rf = RandomForestClassifier(n_estimators=300, random_state=random_state, n_jobs=-1)

    dt.fit(X_train, y_train)
    rf.fit(X_train, y_train)

    # 3) visualization (separate simplified models for readability)
    if visualize:
        # A readable tree (not necessarily the same as dt used in evaluation)
        dt_vis = DecisionTreeClassifier(
            max_depth=3,
            min_samples_leaf=50,
            random_state=random_state
        )
        dt_vis.fit(X_train, y_train)

        plt.figure(figsize=(22, 10))
        plot_tree(
            dt_vis,
            feature_names=X_train.columns,
            class_names=["no", "yes"],
            filled=True,
            rounded=True,
            fontsize=10
        )
        plt.title(f"Decision Tree Visualization (max_depth=3) — {scaler_label}")
        plt.show()

        # Show one tree from the forest (also truncate depth for readability)
        rf_one_tree = rf.estimators_[0]
        plt.figure(figsize=(22, 10))
        plot_tree(
            rf_one_tree,
            feature_names=X_train.columns,
            class_names=["no", "yes"],
            filled=True,
            rounded=True,
            max_depth=3,
            fontsize=10
        )
        plt.title(f"One Tree from RandomForest (max_depth=3) — {scaler_label}")
        plt.show()

    # 4) probabilities for curves
    dt_scores = dt.predict_proba(X_test)[:, 1]
    rf_scores = rf.predict_proba(X_test)[:, 1]

    # 5) ROC + AUC
    fpr_dt, tpr_dt, _ = roc_curve(y_test, dt_scores, pos_label=1)
    fpr_rf, tpr_rf, _ = roc_curve(y_test, rf_scores, pos_label=1)
    auc_dt = auc(fpr_dt, tpr_dt)
    auc_rf = auc(fpr_rf, tpr_rf)

    plt.figure(figsize=(7, 5))
    plt.plot(fpr_dt, tpr_dt, label=f"Decision Tree (AUC={auc_dt:.3f})")
    plt.plot(fpr_rf, tpr_rf, label=f"Random Forest (AUC={auc_rf:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve on Test Set — {scaler_label}")
    plt.legend()
    plt.show()

    # 6) PR + Average Precision
    prec_dt, rec_dt, _ = precision_recall_curve(y_test, dt_scores, pos_label=1)
    prec_rf, rec_rf, _ = precision_recall_curve(y_test, rf_scores, pos_label=1)
    ap_dt = average_precision_score(y_test, dt_scores)
    ap_rf = average_precision_score(y_test, rf_scores)

    plt.figure(figsize=(7, 5))
    plt.plot(rec_dt, prec_dt, label=f"Decision Tree (AP={ap_dt:.3f})")
    plt.plot(rec_rf, prec_rf, label=f"Random Forest (AP={ap_rf:.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Precision–Recall (RP) Curve on Test Set — {scaler_label}")
    plt.legend()
    plt.show()

    print("\n--- Final Test Metrics ---")
    print(f"Decision Tree:  ROC-AUC={auc_dt:.3f} | PR AveragePrecision={ap_dt:.3f}")
    print(f"Random Forest: ROC-AUC={auc_rf:.3f} | PR AveragePrecision={ap_rf:.3f}")

    return [
        {"scaler": scaler_label, "model": "DecisionTree",  "ROC_AUC": auc_dt, "AvgPrecision": ap_dt},
        {"scaler": scaler_label, "model": "RandomForest", "ROC_AUC": auc_rf, "AvgPrecision": ap_rf},
    ]


# ---- Run evaluation for BOTH scalers ----
results = []
results += evaluate_models_on_scaler(X_standard, y, "StandardScaler", visualize=True)
results += evaluate_models_on_scaler(X_minmax,  y, "MinMaxScaler",  visualize=True)

results_df = pd.DataFrame(results)
print("\n===== Summary table (both scalers) =====")
print(results_df)

results_df.to_csv("exercise2_results.csv", index=False)
print("\nSaved: exercise2_results.csv")
