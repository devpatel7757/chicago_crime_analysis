# ============================================================
#   CHICAGO CRIME DATASET - FULL EDA & DATA CLEANING PIPELINE
#   Update FILE_PATH below to point to your local CSV file
# ============================================================

# 0. IMPORTS & SETTINGS
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import warnings
import os

warnings.filterwarnings("ignore")

pd.set_option("display.max_columns", 50)
pd.set_option("display.float_format", "{:.2f}".format)

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)

PLOT_DIR = "eda_plots"
os.makedirs(PLOT_DIR, exist_ok=True)

# ============================================================
# >>> UPDATE THIS PATH TO YOUR LOCAL FILE <<<
FILE_PATH = "/Users/devarshi/Desktop/PROJECTS/Crimes_-_2001_to_Present_20260421-2.csv"
# ============================================================

SAMPLE_SIZE  = 200_000
RANDOM_STATE = 42
TARGET       = "arrest"


def save_fig(name):
    path = os.path.join(PLOT_DIR, name + ".png")
    plt.savefig(path, bbox_inches="tight", dpi=120)
    plt.close()
    print("   Plot saved ->", path)


# ============================================================
# STEP 1 - LOAD & INSPECT
# ============================================================
print("")
print("=" * 60)
print("STEP 1 - LOAD & INSPECT DATASET")
print("=" * 60)

print("Reading file:", FILE_PATH)
df_raw = pd.read_csv(FILE_PATH, low_memory=False)
print("Loaded ->", df_raw.shape[0], "rows x", df_raw.shape[1], "columns")

print("\n-- First 5 rows:")
print(df_raw.head())

print("\n-- Column names:")
print(df_raw.columns.tolist())

print("\n-- Data types:")
print(df_raw.dtypes)

print("\n-- Summary statistics (numeric):")
print(df_raw.describe())

print("\n-- Summary statistics (categorical):")
print(df_raw.describe(include=["object", "bool"]))

num_cols  = df_raw.select_dtypes(include=["int64", "float64"]).columns.tolist()
cat_cols  = df_raw.select_dtypes(include=["object", "bool"]).columns.tolist()
date_hint = [c for c in df_raw.columns if "date" in c.lower() or "time" in c.lower()]

print("\n-- Numeric  columns (" + str(len(num_cols)) + "):", num_cols)
print("-- Categorical columns (" + str(len(cat_cols)) + "):", cat_cols)
print("-- Potential datetime columns:", date_hint)

missing     = df_raw.isnull().sum()
missing_pct = (missing / len(df_raw) * 100).round(2)
missing_df  = pd.DataFrame({"missing_count": missing, "missing_%": missing_pct})
missing_df  = missing_df[missing_df["missing_count"] > 0].sort_values("missing_%", ascending=False)
print("\n-- Missing values:")
print(missing_df)


# ============================================================
# STEP 2 - DATA CLEANING
# ============================================================
print("")
print("=" * 60)
print("STEP 2 - DATA CLEANING")
print("=" * 60)

df = df_raw.copy()

# 2a. Standardise column names
print("\n[2a] Standardising column names...")
df.columns = (
    df.columns
    .str.strip()
    .str.lower()
    .str.replace(r"[\s\-/]+", "_", regex=True)
    .str.replace(r"[^\w]", "", regex=True)
)
print("     New columns:", df.columns.tolist())

# 2b. Remove duplicates
print("\n[2b] Removing duplicate rows...")
n_before = len(df)
df.drop_duplicates(inplace=True)
print("     Removed", n_before - len(df), "duplicates  (", n_before, "->", len(df), ")")

# 2c. Convert data types
print("\n[2c] Converting data types...")

for col in ["date", "updated_on"]:
    if col in df.columns:
        df[col] = pd.to_datetime(df[col], errors="coerce")
        print("    ", col, "-> datetime64")

for col in ["arrest", "domestic"]:
    if col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].str.strip().str.upper().map({"TRUE": True, "FALSE": False})
        df[col] = df[col].astype("boolean")
        print("    ", col, "-> boolean")

for col in ["id", "beat", "district", "ward", "community_area", "year"]:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        print("    ", col, "-> numeric")

for col in ["latitude", "longitude", "x_coordinate", "y_coordinate"]:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

# 2d. Fix inconsistent text values
print("\n[2d] Fixing inconsistent text values...")
for col in df.select_dtypes(include="object").columns:
    before = df[col].nunique()
    df[col] = df[col].astype(str).str.strip().str.upper().str.replace(r"\s+", " ", regex=True)
    df[col] = df[col].replace("NAN", np.nan)
    after = df[col].nunique()
    print("    ", col, ": ", before, "->", after, "unique values")

# 2e. Handle missing values
print("\n[2e] Handling missing values...")
for col in df.columns:
    pct = df[col].isnull().mean() * 100
    if pct == 0:
        continue

    if pct > 50:
        print("    WARNING", col, ":", round(pct, 1), "% missing - HIGH, adding flag column")
        df[col + "_was_missing"] = df[col].isnull().astype(int)
        continue

    if df[col].dtype in ["float64", "Int64", "int64"]:
        median_val = df[col].median()
        df[col].fillna(median_val, inplace=True)
        print("    ", col, ":", round(pct, 1), "% missing -> filled with median")

    elif df[col].dtype == object:
        if pct < 5:
            mode_val = df[col].mode()[0]
            df[col].fillna(mode_val, inplace=True)
            print("    ", col, ":", round(pct, 1), "% missing -> filled with mode")
        else:
            df[col].fillna("UNKNOWN", inplace=True)
            print("    ", col, ":", round(pct, 1), "% missing -> filled with UNKNOWN")

    elif str(df[col].dtype) == "boolean":
        df[col].fillna(False, inplace=True)
        print("    ", col, ":", round(pct, 1), "% missing -> filled with False")

# 2f. Outlier detection & capping (IQR)
print("\n[2f] Detecting and capping outliers (IQR method)...")
iqr_cols = [c for c in ["latitude", "longitude", "x_coordinate", "y_coordinate"] if c in df.columns]

for col in iqr_cols:
    Q1    = df[col].quantile(0.25)
    Q3    = df[col].quantile(0.75)
    IQR   = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    n_out = ((df[col] < lower) | (df[col] > upper)).sum()
    if n_out > 0:
        df[col] = df[col].clip(lower=lower, upper=upper)
        print("    ", col, ":", n_out, "outliers capped")

# 2g. Remove irrelevant / constant columns
print("\n[2g] Checking for constant or irrelevant columns...")
for col in list(df.columns):
    if df[col].nunique(dropna=True) <= 1:
        print("    DROPPING", col, "- constant value")
        df.drop(columns=[col], inplace=True)
    elif col == "location":
        print("    DROPPING location - redundant with latitude/longitude")
        df.drop(columns=[col], inplace=True)


# ============================================================
# STEP 3 - EDA
# ============================================================
print("")
print("=" * 60)
print("STEP 3 - EXPLORATORY DATA ANALYSIS")
print("=" * 60)

df_plot = df.sample(min(SAMPLE_SIZE, len(df)), random_state=RANDOM_STATE)

# 3a. Univariate - numeric
print("\n[3a] Univariate analysis - numeric columns...")
num_cleaned = [c for c in df_plot.select_dtypes(include=["float64", "int64"]).columns
               if "_was_missing" not in c]

if num_cleaned:
    n = len(num_cleaned)
    fig, axes = plt.subplots(n, 2, figsize=(14, 4 * n))
    if n == 1:
        axes = [axes]
    for i, col in enumerate(num_cleaned):
        data = df_plot[col].dropna()
        sns.histplot(data, ax=axes[i][0], kde=True, color="steelblue")
        axes[i][0].set_title("Distribution: " + col)
        sns.boxplot(x=data, ax=axes[i][1], color="salmon")
        axes[i][1].set_title("Boxplot: " + col)
    plt.suptitle("Univariate - Numeric Columns", fontsize=15, y=1.01)
    plt.tight_layout()
    save_fig("01_univariate_numeric")

# 3b. Univariate - categorical
print("\n[3b] Univariate analysis - categorical columns...")
cat_plot = [c for c in df_plot.select_dtypes(include="object").columns
            if 1 < df_plot[c].nunique() <= 30]

for col in cat_plot:
    fig, ax = plt.subplots(figsize=(10, 4))
    order = df_plot[col].value_counts().iloc[:20].index
    sns.countplot(data=df_plot, y=col, order=order, ax=ax, palette="viridis")
    ax.set_title("Countplot: " + col + " (top 20)")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    plt.tight_layout()
    save_fig("02_countplot_" + col)

# 3c. Bivariate - vs target
if TARGET in df_plot.columns:
    print("\n[3c] Bivariate analysis vs target:", TARGET)

    for col in num_cleaned:
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.boxplot(data=df_plot, x=TARGET, y=col, ax=ax, palette="Set2")
        ax.set_title(col + " by " + TARGET)
        plt.tight_layout()
        save_fig("03_bivariate_" + col + "_vs_" + TARGET)

    for col in cat_plot:
        top_cats = df_plot[col].value_counts().iloc[:10].index
        sub = df_plot[df_plot[col].isin(top_cats)]
        arrest_rate = sub.groupby(col)[TARGET].mean().sort_values(ascending=False)
        fig, ax = plt.subplots(figsize=(10, 4))
        arrest_rate.plot(kind="bar", ax=ax, color="teal", edgecolor="white")
        ax.set_title("Arrest rate by " + col)
        ax.set_ylabel("Arrest rate")
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
        plt.tight_layout()
        save_fig("03_arrestrate_" + col)

# 3d. Correlation heatmap
print("\n[3d] Correlation heatmap...")
corr_cols = [c for c in df_plot.select_dtypes(include=["float64", "int64"]).columns
             if "_was_missing" not in c and df_plot[c].nunique() > 1]

if len(corr_cols) >= 2:
    corr_matrix = df_plot[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(max(8, len(corr_cols)), max(6, len(corr_cols) - 1)))
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm",
                linewidths=0.5, ax=ax, center=0)
    ax.set_title("Correlation Heatmap")
    plt.tight_layout()
    save_fig("04_correlation_heatmap")

# 3e. Time series trend
if "date" in df.columns and pd.api.types.is_datetime64_any_dtype(df["date"]):
    print("\n[3e] Monthly crime trend...")
    ts = df.set_index("date").resample("ME").size().rename("crime_count")
    fig, ax = plt.subplots(figsize=(14, 4))
    ts.plot(ax=ax, color="steelblue", linewidth=1.5)
    ax.set_title("Monthly Crime Count Over Time")
    ax.set_ylabel("Number of Crimes")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    plt.tight_layout()
    save_fig("05_monthly_crime_trend")


# ============================================================
# STEP 4 - FEATURE ENGINEERING
# ============================================================
print("")
print("=" * 60)
print("STEP 4 - FEATURE ENGINEERING")
print("=" * 60)

# 4a. Date parts
if "date" in df.columns and pd.api.types.is_datetime64_any_dtype(df["date"]):
    print("[4a] Extracting date parts...")
    df["crime_year"]      = df["date"].dt.year
    df["crime_month"]     = df["date"].dt.month
    df["crime_day"]       = df["date"].dt.day
    df["crime_hour"]      = df["date"].dt.hour
    df["crime_dayofweek"] = df["date"].dt.dayofweek
    df["crime_quarter"]   = df["date"].dt.quarter
    df["is_weekend"]      = df["crime_dayofweek"].isin([5, 6]).astype(int)
    df["is_night"]        = df["crime_hour"].apply(lambda h: 1 if (h >= 20 or h < 6) else 0)
    print("     Created: crime_year, crime_month, crime_day, crime_hour,")
    print("              crime_dayofweek, crime_quarter, is_weekend, is_night")

# 4b. Boolean encoding
print("\n[4b] Encoding boolean columns...")
for col in ["arrest", "domestic"]:
    if col in df.columns:
        df[col + "_encoded"] = df[col].astype(int)
        print("    ", col, "->", col + "_encoded  (0/1)")

# 4c. Frequency encoding (high cardinality)
print("\n[4c] Frequency-encoding high-cardinality categoricals...")
high_card = [c for c in df.select_dtypes("object").columns if df[c].nunique() > 30]
for col in high_card:
    freq = df[col].value_counts(normalize=True)
    df[col + "_freq_enc"] = df[col].map(freq)
    print("    ", col, "->", col + "_freq_enc")

# 4d. Label encoding (low cardinality)
print("\n[4d] Label-encoding low-cardinality categoricals...")
low_card = [c for c in df.select_dtypes("object").columns if 2 <= df[c].nunique() <= 30]
for col in low_card:
    df[col + "_le"] = df[col].astype("category").cat.codes
    print("    ", col, "->", col + "_le")


# ============================================================
# STEP 5 - FINAL DELIVERABLES
# ============================================================
print("")
print("=" * 60)
print("STEP 5 - FINAL DELIVERABLES")
print("=" * 60)

print("\n-- BEFORE vs AFTER CLEANING --")
summary = pd.DataFrame({
    "Metric": [
        "Rows",
        "Columns",
        "Missing values (total)",
        "Duplicate rows",
        "Object columns",
        "Numeric columns",
        "Datetime columns",
    ],
    "Before": [
        df_raw.shape[0],
        df_raw.shape[1],
        int(df_raw.isnull().sum().sum()),
        int(df_raw.duplicated().sum()),
        len(df_raw.select_dtypes("object").columns),
        len(df_raw.select_dtypes(["int64", "float64"]).columns),
        len([c for c in df_raw.columns if "date" in c.lower()]),
    ],
    "After": [
        df.shape[0],
        df.shape[1],
        int(df.isnull().sum().sum()),
        int(df.duplicated().sum()),
        len(df.select_dtypes("object").columns),
        len(df.select_dtypes(["int64", "float64"]).columns),
        len([c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]),
    ],
})
print(summary.to_string(index=False))

OUTPUT_FILE = "cleaned_dataset.csv"
print("\nSaving cleaned dataset to:", OUTPUT_FILE)
df.to_csv(OUTPUT_FILE, index=False)
size_mb = round(os.path.getsize(OUTPUT_FILE) / 1e6, 1)
print("Saved ->", OUTPUT_FILE, "(", size_mb, "MB )")

print("")
print("=" * 60)
print("PIPELINE COMPLETE")
print("  Plots  ->  ./" + PLOT_DIR + "/")
print("  Data   ->  ./" + OUTPUT_FILE)
print("=" * 60)

