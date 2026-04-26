import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings
warnings.filterwarnings("ignore")

FILE_PATH = "/Users/devarshi/Desktop/PROJECTS/Crimes_-_2001_to_Present_20260421-2.csv"
OUTPUT_DIR = "/Users/devarshi/Desktop/PROJECTS/step1_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)

print("Loading data...")
df = pd.read_csv(FILE_PATH, low_memory=False)
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
df["date"] = pd.to_datetime(df["date"], errors="coerce")
df["year"]        = df["date"].dt.year
df["month"]       = df["date"].dt.month
df["hour"]        = df["date"].dt.hour
df["dayofweek"]   = df["date"].dt.day_name()
df["month_name"]  = df["date"].dt.month_name()
print("Done. Rows:", len(df))


# ── PLOT 1: Crimes per year ──────────────────────────────────
print("Plot 1: Crimes per year...")
yearly = df.groupby("year").size().reset_index(name="crime_count")
yearly = yearly[(yearly["year"] >= 2001) & (yearly["year"] <= 2026)]

fig, ax = plt.subplots(figsize=(14, 5))
bars = ax.bar(yearly["year"], yearly["crime_count"], color="steelblue", edgecolor="white", width=0.7)
ax.plot(yearly["year"], yearly["crime_count"], color="navy", linewidth=2, marker="o", markersize=4)
for bar, val in zip(bars, yearly["crime_count"]):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1500,
            f"{val/1000:.0f}K", ha="center", va="bottom", fontsize=8)
ax.set_title("Total Crimes Per Year (2001-2026)", fontsize=14, fontweight="bold")
ax.set_xlabel("Year")
ax.set_ylabel("Number of Crimes")
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x/1000)}K"))
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "01_crimes_per_year.png"), dpi=150, bbox_inches="tight")
plt.close()
print("   Saved: 01_crimes_per_year.png")


# ── PLOT 2: Crimes by month ──────────────────────────────────
print("Plot 2: Crimes by month...")
month_order = ["January","February","March","April","May","June",
               "July","August","September","October","November","December"]
monthly = df.groupby("month_name").size().reindex(month_order).reset_index(name="crime_count")

fig, ax = plt.subplots(figsize=(12, 5))
colors = sns.color_palette("Blues_d", len(month_order))
ax.bar(monthly["month_name"], monthly["crime_count"], color=colors, edgecolor="white")
ax.set_title("Crimes by Month (All Years Combined)", fontsize=14, fontweight="bold")
ax.set_xlabel("Month")
ax.set_ylabel("Number of Crimes")
ax.set_xticklabels(month_order, rotation=30, ha="right")
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x/1000)}K"))
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "02_crimes_by_month.png"), dpi=150, bbox_inches="tight")
plt.close()
print("   Saved: 02_crimes_by_month.png")


# ── PLOT 3: Crimes by hour of day ───────────────────────────
print("Plot 3: Crimes by hour...")
hourly = df.groupby("hour").size().reset_index(name="crime_count")

fig, ax = plt.subplots(figsize=(12, 5))
ax.fill_between(hourly["hour"], hourly["crime_count"], alpha=0.3, color="coral")
ax.plot(hourly["hour"], hourly["crime_count"], color="coral", linewidth=2.5, marker="o", markersize=5)
peak_hour = hourly.loc[hourly["crime_count"].idxmax(), "hour"]
ax.axvline(peak_hour, color="red", linestyle="--", linewidth=1.5, label=f"Peak hour: {peak_hour}:00")
ax.set_title("Crimes by Hour of Day", fontsize=14, fontweight="bold")
ax.set_xlabel("Hour (0 = midnight)")
ax.set_ylabel("Number of Crimes")
ax.set_xticks(range(0, 24))
ax.legend()
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x/1000)}K"))
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "03_crimes_by_hour.png"), dpi=150, bbox_inches="tight")
plt.close()
print("   Saved: 03_crimes_by_hour.png")


# ── PLOT 4: Crimes by day of week ───────────────────────────
print("Plot 4: Crimes by day of week...")
day_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
daily = df.groupby("dayofweek").size().reindex(day_order).reset_index(name="crime_count")

fig, ax = plt.subplots(figsize=(10, 5))
palette = ["#e07b54" if d in ["Friday","Saturday","Sunday"] else "steelblue" for d in day_order]
ax.bar(daily["dayofweek"], daily["crime_count"], color=palette, edgecolor="white")
ax.set_title("Crimes by Day of Week", fontsize=14, fontweight="bold")
ax.set_xlabel("Day")
ax.set_ylabel("Number of Crimes")
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x/1000)}K"))
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "04_crimes_by_day.png"), dpi=150, bbox_inches="tight")
plt.close()
print("   Saved: 04_crimes_by_day.png")


# ── PLOT 5: Top 10 crime types ───────────────────────────────
print("Plot 5: Top 10 crime types...")
top_crimes = df["primary_type"].value_counts().head(10).reset_index()
top_crimes.columns = ["crime_type", "count"]

fig, ax = plt.subplots(figsize=(12, 6))
bars = ax.barh(top_crimes["crime_type"][::-1], top_crimes["count"][::-1],
               color=sns.color_palette("viridis", 10)[::-1], edgecolor="white")
for bar, val in zip(bars, top_crimes["count"][::-1]):
    ax.text(bar.get_width() + 5000, bar.get_y() + bar.get_height()/2,
            f"{val/1000:.0f}K", va="center", fontsize=9)
ax.set_title("Top 10 Crime Types", fontsize=14, fontweight="bold")
ax.set_xlabel("Number of Crimes")
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x/1000)}K"))
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "05_top10_crime_types.png"), dpi=150, bbox_inches="tight")
plt.close()
print("   Saved: 05_top10_crime_types.png")


# ── PLOT 6: Arrest rate by year ──────────────────────────────
print("Plot 6: Arrest rate by year...")
arrest_rate = df.groupby("year")["arrest"].mean().reset_index()
arrest_rate = arrest_rate[(arrest_rate["year"] >= 2001) & (arrest_rate["year"] <= 2026)]
arrest_rate["arrest_pct"] = (arrest_rate["arrest"] * 100).round(1)

fig, ax = plt.subplots(figsize=(14, 5))
ax.fill_between(arrest_rate["year"], arrest_rate["arrest_pct"], alpha=0.2, color="green")
ax.plot(arrest_rate["year"], arrest_rate["arrest_pct"], color="green", linewidth=2.5,
        marker="o", markersize=5)
for _, row in arrest_rate.iterrows():
    if row["year"] % 5 == 0:
        ax.annotate(f"{row['arrest_pct']}%", (row["year"], row["arrest_pct"]),
                    textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
ax.set_title("Arrest Rate by Year (%)", fontsize=14, fontweight="bold")
ax.set_xlabel("Year")
ax.set_ylabel("Arrest Rate (%)")
ax.set_ylim(0, 50)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "06_arrest_rate_by_year.png"), dpi=150, bbox_inches="tight")
plt.close()
print("   Saved: 06_arrest_rate_by_year.png")


# ── SUMMARY TABLE ────────────────────────────────────────────
print("\nGenerating summary table...")
summary = {
    "Total crimes":            f"{len(df):,}",
    "Year range":              f"{int(df['year'].min())} - {int(df['year'].max())}",
    "Peak year":               f"{yearly.loc[yearly['crime_count'].idxmax(), 'year']}",
    "Lowest year":             f"{yearly.loc[yearly['crime_count'].idxmin(), 'year']}",
    "Peak month":              monthly.loc[monthly['crime_count'].idxmax(), 'month_name'],
    "Quietest month":          monthly.loc[monthly['crime_count'].idxmin(), 'month_name'],
    "Peak hour":               f"{peak_hour}:00",
    "Most common crime":       top_crimes.iloc[0]['crime_type'],
    "Overall arrest rate":     f"{df['arrest'].mean()*100:.1f}%",
    "Domestic crimes":         f"{df['domestic'].mean()*100:.1f}% of all crimes",
}

print("\n" + "="*50)
print("STEP 1 SUMMARY")
print("="*50)
for k, v in summary.items():
    print(f"  {k:<28} {v}")

print("\n" + "="*50)
print("ALL PLOTS SAVED TO:")
print(f"  {OUTPUT_DIR}")
print("="*50)
print("\nStep 1 COMPLETE.")