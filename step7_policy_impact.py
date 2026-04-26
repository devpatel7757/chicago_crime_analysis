import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import numpy as np
from scipy import stats
import os
import warnings
warnings.filterwarnings("ignore")

FILE_PATH  = "/Users/devarshi/Desktop/PROJECTS/Crimes_-_2001_to_Present_20260421-2.csv"
OUTPUT_DIR = "/Users/devarshi/Desktop/PROJECTS/step7_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)

print("Loading data...")
df = pd.read_csv(FILE_PATH, low_memory=False)
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
df["date"]  = pd.to_datetime(df["date"], errors="coerce")
df["year"]  = df["date"].dt.year
df = df[(df["year"] >= 2001) & (df["year"] <= 2025)].copy()
print(f"Done. {len(df):,} rows loaded.")

# Key policy milestone years
MILESTONES = {
    2008: "Financial Crisis",
    2012: "Chicago NATO Summit",
    2016: "Crime Surge",
    2020: "COVID-19 Pandemic",
    2023: "Post-Pandemic"
}

yearly = df.groupby("year").agg(
    total_crimes  = ("arrest", "count"),
    total_arrests = ("arrest", "sum")
).reset_index()
yearly["arrest_rate"] = (yearly["total_arrests"] / yearly["total_crimes"] * 100).round(2)
yearly["pct_change"]  = yearly["total_crimes"].pct_change() * 100


# ── PLOT 1: Crime trend with milestones ─────────────────────
print("Plot 1: Crime trend with milestones...")
fig, ax = plt.subplots(figsize=(16, 6))
ax.fill_between(yearly["year"], yearly["total_crimes"], alpha=0.15, color="steelblue")
ax.plot(yearly["year"], yearly["total_crimes"], color="steelblue",
        linewidth=2.5, marker="o", markersize=5)

colors_m = ["#e74c3c","#e67e22","#9b59b6","#2ecc71","#3498db"]
for i, (yr, label) in enumerate(MILESTONES.items()):
    ax.axvline(yr, color=colors_m[i], linestyle="--", linewidth=1.8, alpha=0.8)
    ax.text(yr + 0.1,
            yearly["total_crimes"].max() * 0.95 - i * yearly["total_crimes"].max() * 0.06,
            f"{yr}: {label}", fontsize=8, color=colors_m[i], fontweight="bold")

ax.set_title("Chicago Crime Trend with Key Milestones (2001-2025)",
             fontsize=14, fontweight="bold")
ax.set_xlabel("Year")
ax.set_ylabel("Total Crimes")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x/1000)}K"))
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "01_crime_trend_milestones.png"), dpi=150, bbox_inches="tight")
plt.close()
print("   Saved: 01_crime_trend_milestones.png")


# ── PLOT 2: Before vs after each milestone ───────────────────
print("Plot 2: Before vs after milestones...")
fig, axes = plt.subplots(1, len(MILESTONES), figsize=(20, 6), sharey=False)
for i, (yr, label) in enumerate(MILESTONES.items()):
    before = yearly[yearly["year"].between(yr-3, yr-1)]["total_crimes"].mean()
    after  = yearly[yearly["year"].between(yr+1, yr+3)]["total_crimes"].mean()
    pct    = ((after - before) / before * 100)
    color  = "#e74c3c" if pct > 0 else "#2ecc71"
    axes[i].bar(["Before", "After"], [before, after],
                color=["steelblue", color], edgecolor="white", width=0.5)
    axes[i].set_title(f"{yr}\n{label}", fontsize=9, fontweight="bold")
    axes[i].set_ylabel("Avg Crimes/Year")
    axes[i].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x/1000)}K"))
    axes[i].text(0.5, max(before, after) * 1.02,
                 f"{pct:+.1f}%", ha="center", fontsize=11,
                 fontweight="bold", color=color)
plt.suptitle("Crime Change Before vs After Key Milestones (3-Year Window)",
             fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "02_before_after_milestones.png"), dpi=150, bbox_inches="tight")
plt.close()
print("   Saved: 02_before_after_milestones.png")


# ── PLOT 3: Arrest rate trend over years ─────────────────────
print("Plot 3: Arrest rate trend...")
fig, ax = plt.subplots(figsize=(16, 5))
ax.fill_between(yearly["year"], yearly["arrest_rate"], alpha=0.2, color="green")
ax.plot(yearly["year"], yearly["arrest_rate"], color="green",
        linewidth=2.5, marker="o", markersize=5)
for yr, label in MILESTONES.items():
    ax.axvline(yr, color="gray", linestyle="--", linewidth=1.2, alpha=0.6)
ax.set_title("Arrest Rate Trend Over Years (%)", fontsize=14, fontweight="bold")
ax.set_xlabel("Year")
ax.set_ylabel("Arrest Rate (%)")
ax.set_ylim(0, 40)
for _, row in yearly.iterrows():
    if row["year"] % 4 == 0:
        ax.annotate(f"{row['arrest_rate']:.0f}%",
                    (row["year"], row["arrest_rate"]),
                    textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "03_arrest_rate_trend.png"), dpi=150, bbox_inches="tight")
plt.close()
print("   Saved: 03_arrest_rate_trend.png")


# ── PLOT 4: Crime type shifts over time ──────────────────────
print("Plot 4: Crime type shifts...")
top6 = df["primary_type"].value_counts().head(6).index.tolist()
type_yr = df[df["primary_type"].isin(top6)].groupby(
    ["year","primary_type"]).size().reset_index(name="count")

fig, ax = plt.subplots(figsize=(16, 6))
palette = sns.color_palette("tab10", len(top6))
for i, crime in enumerate(top6):
    sub = type_yr[type_yr["primary_type"] == crime]
    ax.plot(sub["year"], sub["count"], label=crime,
            linewidth=2, marker="o", markersize=3, color=palette[i])
ax.set_title("Top 6 Crime Types Over Time", fontsize=14, fontweight="bold")
ax.set_xlabel("Year")
ax.set_ylabel("Number of Crimes")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x/1000)}K"))
ax.legend(loc="upper right", fontsize=9)
for yr in MILESTONES:
    ax.axvline(yr, color="gray", linestyle="--", linewidth=1, alpha=0.4)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "04_crime_type_shifts.png"), dpi=150, bbox_inches="tight")
plt.close()
print("   Saved: 04_crime_type_shifts.png")


# ── PLOT 5: Statistical significance test ───────────────────
print("Plot 5: Statistical test...")
periods = {
    "2001-2007 (Pre-Crisis)":   df[df["year"].between(2001,2007)],
    "2008-2015 (Post-Crisis)":  df[df["year"].between(2008,2015)],
    "2016-2019 (Crime Surge)":  df[df["year"].between(2016,2019)],
    "2020-2025 (COVID+)":       df[df["year"].between(2020,2025)],
}
period_yearly = {}
for name, data in periods.items():
    yc = data.groupby("year").size().values
    period_yearly[name] = yc

fig, axes = plt.subplots(1, 4, figsize=(18, 5))
colors_p = ["#3498db","#e67e22","#e74c3c","#9b59b6"]
for i, (name, vals) in enumerate(period_yearly.items()):
    axes[i].bar(range(len(vals)), vals, color=colors_p[i], edgecolor="white")
    axes[i].set_title(name, fontsize=9, fontweight="bold")
    axes[i].set_ylabel("Crimes/Year")
    axes[i].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x/1000)}K"))
    axes[i].text(0.5, 0.95, f"Avg: {np.mean(vals)/1000:.0f}K/yr",
                 transform=axes[i].transAxes, ha="center",
                 fontsize=9, color="white",
                 bbox=dict(boxstyle="round", facecolor=colors_p[i], alpha=0.8))
plt.suptitle("Crime Volume by Policy Period", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "05_crime_by_policy_period.png"), dpi=150, bbox_inches="tight")
plt.close()
print("   Saved: 05_crime_by_policy_period.png")


# ── PLOT 6: COVID impact deep dive ───────────────────────────
print("Plot 6: COVID impact...")
covid = yearly[yearly["year"].between(2018, 2024)].copy()
fig, ax1 = plt.subplots(figsize=(13, 5))
ax2 = ax1.twinx()
ax1.bar(covid["year"], covid["total_crimes"],
        color="steelblue", alpha=0.6, label="Total Crimes", width=0.4)
ax2.plot(covid["year"], covid["arrest_rate"],
         color="red", linewidth=2.5, marker="o", markersize=7, label="Arrest Rate %")
ax1.set_title("COVID-19 Impact on Crime & Arrest Rate (2018-2024)",
              fontsize=13, fontweight="bold")
ax1.set_xlabel("Year")
ax1.set_ylabel("Total Crimes", color="steelblue")
ax2.set_ylabel("Arrest Rate (%)", color="red")
ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x/1000)}K"))
ax1.axvline(2020, color="orange", linestyle="--", linewidth=2, label="COVID Start")
ax1.legend(loc="upper left")
ax2.legend(loc="upper right")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "06_covid_impact.png"), dpi=150, bbox_inches="tight")
plt.close()
print("   Saved: 06_covid_impact.png")


# ── PRINT SUMMARY ────────────────────────────────────────────
print("\n" + "="*55)
print("STEP 7 SUMMARY — POLICY IMPACT ANALYSIS")
print("="*55)
peak_yr = yearly.loc[yearly["total_crimes"].idxmax()]
low_yr  = yearly.loc[yearly["total_crimes"].idxmin()]
print(f"  Peak crime year:    {int(peak_yr['year'])}  ({int(peak_yr['total_crimes']):,} crimes)")
print(f"  Lowest crime year:  {int(low_yr['year'])}   ({int(low_yr['total_crimes']):,} crimes)")
print(f"  Overall reduction:  {((low_yr['total_crimes']-peak_yr['total_crimes'])/peak_yr['total_crimes']*100):.1f}%")
print(f"\n  BEFORE vs AFTER KEY MILESTONES:")
for yr, label in MILESTONES.items():
    before = yearly[yearly["year"].between(yr-3,yr-1)]["total_crimes"].mean()
    after  = yearly[yearly["year"].between(yr+1,yr+3)]["total_crimes"].mean()
    pct    = ((after-before)/before*100)
    arrow  = "↑" if pct > 0 else "↓"
    print(f"    {yr} {label:<25} {arrow} {abs(pct):.1f}%")
print("\n" + "="*55)
print("ALL OUTPUTS SAVED TO:")
print(f"  {OUTPUT_DIR}")
print("="*55)
print("\nStep 7 COMPLETE.")
