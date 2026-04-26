import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import os
import warnings
warnings.filterwarnings("ignore")

FILE_PATH  = "/Users/devarshi/Desktop/PROJECTS/Crimes_-_2001_to_Present_20260421-2.csv"
OUTPUT_DIR = "/Users/devarshi/Desktop/PROJECTS/step8_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)

print("Loading data...")
df = pd.read_csv(FILE_PATH, low_memory=False)
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
df["date"]      = pd.to_datetime(df["date"], errors="coerce")
df["year"]      = df["date"].dt.year
df["hour"]      = df["date"].dt.hour
df["month"]     = df["date"].dt.month
df["dayofweek"] = df["date"].dt.dayofweek
df["is_night"]  = df["hour"].apply(lambda h: 1 if (h >= 20 or h < 6) else 0)
df["is_weekend"]= df["dayofweek"].isin([5,6]).astype(int)
df = df[df["year"] >= 2020].copy()
df = df[df["district"] > 0].copy()
print(f"Done. {len(df):,} records from 2020-2026.")


# ── BUILD FEATURES FOR CLUSTERING ───────────────────────────
print("Building cluster features per district...")
cluster_df = df.groupby("district").agg(
    total_crimes   = ("arrest",    "count"),
    arrest_rate    = ("arrest",    "mean"),
    domestic_rate  = ("domestic",  "mean"),
    avg_hour       = ("hour",      "mean"),
    night_rate     = ("is_night",  "mean"),
    weekend_rate   = ("is_weekend","mean"),
    avg_month      = ("month",     "mean"),
).reset_index()

cluster_df["arrest_rate"]   = (cluster_df["arrest_rate"]  * 100).round(2)
cluster_df["domestic_rate"] = (cluster_df["domestic_rate"]* 100).round(2)
cluster_df["night_rate"]    = (cluster_df["night_rate"]   * 100).round(2)
cluster_df["weekend_rate"]  = (cluster_df["weekend_rate"] * 100).round(2)

features = ["total_crimes","arrest_rate","domestic_rate",
            "avg_hour","night_rate","weekend_rate"]
X = cluster_df[features].fillna(0)

scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Find optimal K using elbow method
print("Finding optimal clusters...")
inertias = []
K_range  = range(2, 8)
for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertias.append(km.inertia_)


# ── PLOT 1: Elbow curve ──────────────────────────────────────
print("Plot 1: Elbow curve...")
fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(list(K_range), inertias, marker="o", color="steelblue",
        linewidth=2.5, markersize=8)
ax.set_title("Elbow Method — Optimal Number of Clusters",
             fontsize=14, fontweight="bold")
ax.set_xlabel("Number of Clusters (K)")
ax.set_ylabel("Inertia")
ax.axvline(3, color="red", linestyle="--", linewidth=1.5, label="Optimal K=3")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "01_elbow_curve.png"), dpi=150, bbox_inches="tight")
plt.close()
print("   Saved: 01_elbow_curve.png")


# ── APPLY KMEANS WITH K=3 ────────────────────────────────────
K = 3
km_final = KMeans(n_clusters=K, random_state=42, n_init=10)
cluster_df["cluster"] = km_final.fit_predict(X_scaled)

# Label clusters meaningfully
cluster_means = cluster_df.groupby("cluster")["total_crimes"].mean()
sorted_clusters = cluster_means.sort_values(ascending=False).index.tolist()
label_map = {sorted_clusters[0]: "High Crime Zone",
             sorted_clusters[1]: "Medium Crime Zone",
             sorted_clusters[2]: "Low Crime Zone"}
cluster_df["cluster_label"] = cluster_df["cluster"].map(label_map)
cluster_colors = {"High Crime Zone":   "#e74c3c",
                  "Medium Crime Zone":  "#e67e22",
                  "Low Crime Zone":     "#2ecc71"}


# ── PLOT 2: PCA scatter plot ─────────────────────────────────
print("Plot 2: PCA scatter...")
pca    = PCA(n_components=2)
X_pca  = pca.fit_transform(X_scaled)
cluster_df["pca1"] = X_pca[:, 0]
cluster_df["pca2"] = X_pca[:, 1]

fig, ax = plt.subplots(figsize=(11, 7))
for label, grp in cluster_df.groupby("cluster_label"):
    ax.scatter(grp["pca1"], grp["pca2"],
               label=label, color=cluster_colors[label],
               s=200, alpha=0.85, edgecolors="white", linewidth=1.5)
    for _, row in grp.iterrows():
        ax.annotate(f"D{int(row['district'])}",
                    (row["pca1"], row["pca2"]),
                    fontsize=8, ha="center", va="bottom")
ax.set_title("District Crime Clusters (PCA Visualization)",
             fontsize=14, fontweight="bold")
ax.set_xlabel(f"PCA Component 1 ({pca.explained_variance_ratio_[0]*100:.1f}% variance)")
ax.set_ylabel(f"PCA Component 2 ({pca.explained_variance_ratio_[1]*100:.1f}% variance)")
ax.legend(title="Cluster")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "02_pca_scatter.png"), dpi=150, bbox_inches="tight")
plt.close()
print("   Saved: 02_pca_scatter.png")


# ── PLOT 3: Cluster profiles radar/bar ──────────────────────
print("Plot 3: Cluster profiles...")
profile = cluster_df.groupby("cluster_label")[features].mean().reset_index()

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
for i, label in enumerate(["High Crime Zone","Medium Crime Zone","Low Crime Zone"]):
    row = profile[profile["cluster_label"]==label].iloc[0]
    vals = [row[f] for f in features]
    colors_b = [cluster_colors[label]] * len(features)
    axes[i].barh(features, vals, color=colors_b, edgecolor="white")
    axes[i].set_title(label, fontsize=11, fontweight="bold",
                      color=cluster_colors[label])
    axes[i].set_xlabel("Value")
    for spine in ["top","right"]:
        axes[i].spines[spine].set_visible(False)
plt.suptitle("Cluster Feature Profiles", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "03_cluster_profiles.png"), dpi=150, bbox_inches="tight")
plt.close()
print("   Saved: 03_cluster_profiles.png")


# ── PLOT 4: Districts colored by cluster ────────────────────
print("Plot 4: Districts by cluster...")
fig, ax = plt.subplots(figsize=(14, 6))
for label in ["High Crime Zone","Medium Crime Zone","Low Crime Zone"]:
    grp = cluster_df[cluster_df["cluster_label"]==label]
    ax.scatter(grp["district"], grp["total_crimes"],
               label=label, color=cluster_colors[label],
               s=150, alpha=0.9, edgecolors="white", zorder=3)
    for _, row in grp.iterrows():
        ax.annotate(f"D{int(row['district'])}",
                    (row["district"], row["total_crimes"]),
                    textcoords="offset points", xytext=(0,7),
                    fontsize=8, ha="center")
ax.set_title("Districts Colored by Crime Cluster", fontsize=14, fontweight="bold")
ax.set_xlabel("District Number")
ax.set_ylabel("Total Crimes (2020-2026)")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x/1000)}K"))
ax.legend(title="Cluster")
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "04_districts_by_cluster.png"), dpi=150, bbox_inches="tight")
plt.close()
print("   Saved: 04_districts_by_cluster.png")


# ── PLOT 5: Heatmap of cluster features ─────────────────────
print("Plot 5: Feature heatmap...")
heat_data = cluster_df.groupby("cluster_label")[features].mean()
heat_norm = (heat_data - heat_data.min()) / (heat_data.max() - heat_data.min())

fig, ax = plt.subplots(figsize=(12, 5))
sns.heatmap(heat_norm, annot=heat_data.round(1), fmt=".1f",
            cmap="RdYlGn_r", ax=ax, linewidths=0.5,
            cbar_kws={"label":"Normalized Value"})
ax.set_title("Cluster Feature Heatmap (Normalized)", fontsize=14, fontweight="bold")
ax.set_xlabel("Feature")
ax.set_ylabel("Cluster")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "05_cluster_feature_heatmap.png"), dpi=150, bbox_inches="tight")
plt.close()
print("   Saved: 05_cluster_feature_heatmap.png")


# ── PLOT 6: Cluster summary card ────────────────────────────
print("Plot 6: Cluster summary card...")
fig, axes = plt.subplots(1, 3, figsize=(16, 6))
bg_colors = {"High Crime Zone":"#FADBD8","Medium Crime Zone":"#FDEBD0","Low Crime Zone":"#D5F5E3"}
for i, label in enumerate(["High Crime Zone","Medium Crime Zone","Low Crime Zone"]):
    grp  = cluster_df[cluster_df["cluster_label"]==label]
    axes[i].set_facecolor(bg_colors[label])
    axes[i].text(0.5, 0.88, label, transform=axes[i].transAxes,
                 ha="center", fontsize=13, fontweight="bold",
                 color=cluster_colors[label])
    axes[i].text(0.5, 0.72,
                 f"Districts: {', '.join([str(int(d)) for d in sorted(grp['district'])])}",
                 transform=axes[i].transAxes, ha="center", fontsize=9, color="#555")
    axes[i].text(0.5, 0.55,
                 f"Avg Crimes: {grp['total_crimes'].mean():,.0f}",
                 transform=axes[i].transAxes, ha="center", fontsize=11, fontweight="bold")
    axes[i].text(0.5, 0.40,
                 f"Arrest Rate: {grp['arrest_rate'].mean():.1f}%",
                 transform=axes[i].transAxes, ha="center", fontsize=10)
    axes[i].text(0.5, 0.27,
                 f"Night Crime: {grp['night_rate'].mean():.1f}%",
                 transform=axes[i].transAxes, ha="center", fontsize=10)
    axes[i].text(0.5, 0.14,
                 f"Domestic Rate: {grp['domestic_rate'].mean():.1f}%",
                 transform=axes[i].transAxes, ha="center", fontsize=10)
    for spine in axes[i].spines.values():
        spine.set_visible(False)
    axes[i].set_xticks([])
    axes[i].set_yticks([])
plt.suptitle("Crime Cluster Summary Cards", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "06_cluster_summary_cards.png"), dpi=150, bbox_inches="tight")
plt.close()
print("   Saved: 06_cluster_summary_cards.png")

# Save cluster results
cluster_df.to_csv(os.path.join(OUTPUT_DIR, "district_clusters.csv"), index=False)
print("   Saved: district_clusters.csv")


# ── PRINT SUMMARY ────────────────────────────────────────────
print("\n" + "="*55)
print("STEP 8 SUMMARY — CRIME CLUSTERING")
print("="*55)
for label in ["High Crime Zone","Medium Crime Zone","Low Crime Zone"]:
    grp = cluster_df[cluster_df["cluster_label"]==label]
    print(f"\n  {label}:")
    print(f"    Districts:    {sorted([int(d) for d in grp['district']])}")
    print(f"    Avg Crimes:   {grp['total_crimes'].mean():,.0f}")
    print(f"    Arrest Rate:  {grp['arrest_rate'].mean():.1f}%")
    print(f"    Night Crime:  {grp['night_rate'].mean():.1f}%")
print("\n" + "="*55)
print("ALL OUTPUTS SAVED TO:")
print(f"  {OUTPUT_DIR}")
print("="*55)
print("\nStep 8 COMPLETE. ")
