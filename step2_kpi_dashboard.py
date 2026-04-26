import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import os
import warnings
warnings.filterwarnings("ignore")
 
FILE_PATH  = "/Users/devarshi/Desktop/PROJECTS/Crimes_-_2001_to_Present_20260421-2.csv"
OUTPUT_DIR = "/Users/devarshi/Desktop/PROJECTS/step2_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)
 
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
 
print("Loading data...")
df = pd.read_csv(FILE_PATH, low_memory=False)
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
df["date"]  = pd.to_datetime(df["date"], errors="coerce")
df["year"]  = df["date"].dt.year
print(f"Done. {len(df):,} rows loaded.")
 
 
# ── KPI 1: Arrest rate by district ──────────────────────────
print("Plot 1: Arrest rate by district...")
dist = df.groupby("district").agg(
    total  = ("arrest", "count"),
    arrests= ("arrest", "sum")
).reset_index()
dist["arrest_rate"] = (dist["arrests"] / dist["total"] * 100).round(1)
dist = dist[dist["district"] > 0].sort_values("arrest_rate", ascending=False)
 
fig, ax = plt.subplots(figsize=(14, 6))
colors = ["#2ecc71" if r >= 30 else "#e67e22" if r >= 20 else "#e74c3c"
          for r in dist["arrest_rate"]]
bars = ax.bar(dist["district"].astype(int).astype(str),
              dist["arrest_rate"], color=colors, edgecolor="white")
for bar, val in zip(bars, dist["arrest_rate"]):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
            f"{val}%", ha="center", va="bottom", fontsize=8)
ax.axhline(dist["arrest_rate"].mean(), color="navy", linestyle="--",
           linewidth=1.5, label=f"Avg: {dist['arrest_rate'].mean():.1f}%")
ax.set_title("Arrest Rate by District (%)", fontsize=14, fontweight="bold")
ax.set_xlabel("District Number")
ax.set_ylabel("Arrest Rate (%)")
ax.legend()
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor="#2ecc71", label="High (>=30%)"),
                   Patch(facecolor="#e67e22", label="Medium (20-30%)"),
                   Patch(facecolor="#e74c3c", label="Low (<20%)")]
ax.legend(handles=legend_elements, loc="upper right")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "01_arrest_rate_by_district.png"), dpi=150, bbox_inches="tight")
plt.close()
print("   Saved: 01_arrest_rate_by_district.png")
 
 
# ── KPI 2: Crime volume by district ─────────────────────────
print("Plot 2: Crime volume by district...")
dist_vol = df[df["district"] > 0].groupby("district").size().reset_index(name="crime_count")
dist_vol = dist_vol.sort_values("crime_count", ascending=False)
 
fig, ax = plt.subplots(figsize=(14, 6))
ax.bar(dist_vol["district"].astype(int).astype(str),
       dist_vol["crime_count"], color="steelblue", edgecolor="white")
ax.set_title("Total Crime Volume by District", fontsize=14, fontweight="bold")
ax.set_xlabel("District Number")
ax.set_ylabel("Total Crimes")
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x/1000)}K"))
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "02_crime_volume_by_district.png"), dpi=150, bbox_inches="tight")
plt.close()
print("   Saved: 02_crime_volume_by_district.png")
 
 
# ── KPI 3: Year over year % change ──────────────────────────
print("Plot 3: Year over year change...")
yoy = df.groupby("year").size().reset_index(name="crime_count")
yoy = yoy[(yoy["year"] >= 2002) & (yoy["year"] <= 2025)]
yoy["pct_change"] = yoy["crime_count"].pct_change() * 100
 
fig, ax = plt.subplots(figsize=(14, 5))
colors = ["#2ecc71" if x < 0 else "#e74c3c" for x in yoy["pct_change"].fillna(0)]
ax.bar(yoy["year"], yoy["pct_change"], color=colors, edgecolor="white")
ax.axhline(0, color="black", linewidth=0.8)
ax.set_title("Year-over-Year Crime Change (%)", fontsize=14, fontweight="bold")
ax.set_xlabel("Year")
ax.set_ylabel("% Change from Previous Year")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(facecolor="#2ecc71", label="Decrease"),
                   Patch(facecolor="#e74c3c", label="Increase")])
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "03_yoy_change.png"), dpi=150, bbox_inches="tight")
plt.close()
print("   Saved: 03_yoy_change.png")
 
 
# ── KPI 4: Top 5 crime types by district (heatmap) ──────────
print("Plot 4: Crime type heatmap by district...")
top5 = df["primary_type"].value_counts().head(5).index.tolist()
heat = df[df["primary_type"].isin(top5) & (df["district"] > 0)]
pivot = heat.pivot_table(index="primary_type", columns="district",
                         values="year", aggfunc="count", fill_value=0)
 
fig, ax = plt.subplots(figsize=(16, 5))
sns.heatmap(pivot, cmap="YlOrRd", ax=ax, fmt=",",
            annot=False, linewidths=0.3, cbar_kws={"label": "Crime Count"})
ax.set_title("Top 5 Crime Types Across Districts (Heatmap)", fontsize=14, fontweight="bold")
ax.set_xlabel("District")
ax.set_ylabel("Crime Type")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "04_crime_type_district_heatmap.png"), dpi=150, bbox_inches="tight")
plt.close()
print("   Saved: 04_crime_type_district_heatmap.png")
 
 
# ── KPI 5: Domestic vs non-domestic trend ───────────────────
print("Plot 5: Domestic vs non-domestic...")
dom = df.groupby(["year", "domestic"]).size().reset_index(name="count")
dom = dom[(dom["year"] >= 2001) & (dom["year"] <= 2025)]
dom_yes = dom[dom["domestic"] == True]
dom_no  = dom[dom["domestic"] == False]
 
fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(dom_no["year"],  dom_no["count"],  label="Non-Domestic", color="steelblue", linewidth=2, marker="o", markersize=4)
ax.plot(dom_yes["year"], dom_yes["count"], label="Domestic",     color="coral",     linewidth=2, marker="o", markersize=4)
ax.set_title("Domestic vs Non-Domestic Crime Trend", fontsize=14, fontweight="bold")
ax.set_xlabel("Year")
ax.set_ylabel("Number of Crimes")
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x/1000)}K"))
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "05_domestic_vs_nondomestic.png"), dpi=150, bbox_inches="tight")
plt.close()
print("   Saved: 05_domestic_vs_nondomestic.png")
 
 
# ── KPI 6: Summary KPI card ─────────────────────────────────
print("Plot 6: KPI summary card...")
recent  = df[df["year"] == df["year"].max()]
prev    = df[df["year"] == df["year"].max() - 1]
chg     = ((len(recent) - len(prev)) / len(prev) * 100)
arr_now = recent["arrest"].mean() * 100
arr_prv = prev["arrest"].mean()   * 100
dom_pct = df["domestic"].mean()   * 100
 
kpis = [
    ("Total Crimes",        f"{len(df):,}",           "All time"),
    ("This Year Crimes",    f"{len(recent):,}",        f"{chg:+.1f}% vs last year"),
    ("Overall Arrest Rate", f"{df['arrest'].mean()*100:.1f}%", "All time"),
    ("This Year Arrest %",  f"{arr_now:.1f}%",         f"{arr_now-arr_prv:+.1f}% vs last year"),
    ("Domestic Crime %",    f"{dom_pct:.1f}%",         "Of all crimes"),
    ("Total Districts",     f"{df['district'].nunique()}", "Coverage areas"),
]
 
fig, axes = plt.subplots(2, 3, figsize=(14, 6))
axes = axes.flatten()
colors_bg = ["#EBF5FB","#EAF7EF","#FEF9E7","#FDEDEC","#F4ECF7","#EBF5FB"]
for i, (title, value, subtitle) in enumerate(kpis):
    axes[i].set_facecolor(colors_bg[i])
    axes[i].text(0.5, 0.65, value,    transform=axes[i].transAxes,
                 ha="center", va="center", fontsize=26, fontweight="bold", color="#2c3e50")
    axes[i].text(0.5, 0.35, title,    transform=axes[i].transAxes,
                 ha="center", va="center", fontsize=11, color="#7f8c8d")
    axes[i].text(0.5, 0.18, subtitle, transform=axes[i].transAxes,
                 ha="center", va="center", fontsize=9,  color="#95a5a6")
    for spine in axes[i].spines.values():
        spine.set_visible(False)
    axes[i].set_xticks([])
    axes[i].set_yticks([])
fig.suptitle("Chicago Crime — Key Performance Indicators", fontsize=15, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "06_kpi_summary_card.png"), dpi=150, bbox_inches="tight")
plt.close()
print("   Saved: 06_kpi_summary_card.png")
 
 
# ── PRINT KPI SUMMARY ────────────────────────────────────────
print("\n" + "="*50)
print("STEP 2 - KPI SUMMARY")
print("="*50)
print(f"  Total crimes (all time):    {len(df):,}")
print(f"  Crimes this year:           {len(recent):,}  ({chg:+.1f}% vs last year)")
print(f"  Overall arrest rate:        {df['arrest'].mean()*100:.1f}%")
print(f"  This year arrest rate:      {arr_now:.1f}%")
print(f"  Domestic crime share:       {dom_pct:.1f}%")
print(f"  Highest crime district:     District {int(dist_vol.iloc[0]['district'])}")
print(f"  Highest arrest rate dist:   District {int(dist.iloc[0]['district'])} ({dist.iloc[0]['arrest_rate']}%)")
print(f"  Lowest  arrest rate dist:   District {int(dist.iloc[-1]['district'])} ({dist.iloc[-1]['arrest_rate']}%)")
print("\n" + "="*50)
print("ALL PLOTS SAVED TO:")
print(f"  {OUTPUT_DIR}")
print("="*50)
print("\nStep 2 COMPLETE.")