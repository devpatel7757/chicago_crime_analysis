import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import os
import warnings
warnings.filterwarnings("ignore")

FILE_PATH  = "/Users/devarshi/Desktop/PROJECTS/Crimes_-_2001_to_Present_20260421-2.csv"
OUTPUT_DIR = "/Users/devarshi/Desktop/PROJECTS/step6_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)

print("Loading data...")
df = pd.read_csv(FILE_PATH, low_memory=False)
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
df["date"]      = pd.to_datetime(df["date"], errors="coerce")
df["year"]      = df["date"].dt.year
df["hour"]      = df["date"].dt.hour
df["dayofweek"] = df["date"].dt.day_name()
df["month"]     = df["date"].dt.month_name()
df = df[df["year"] >= 2021].copy()
print(f"Done. {len(df):,} records from 2021-2026.")


# Business-relevant crime types
BUSINESS_CRIMES = ["THEFT", "ROBBERY", "BURGLARY", "MOTOR VEHICLE THEFT",
                   "CRIMINAL DAMAGE", "ASSAULT", "BATTERY", "FRAUD"]

day_order   = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
month_order = ["January","February","March","April","May","June",
               "July","August","September","October","November","December"]


# ── PLOT 1: Business crime types breakdown ───────────────────
print("Plot 1: Business crime types...")
biz = df[df["primary_type"].isin(BUSINESS_CRIMES)]
biz_counts = biz["primary_type"].value_counts().reset_index()
biz_counts.columns = ["crime_type","count"]

fig, ax = plt.subplots(figsize=(12, 6))
colors = sns.color_palette("Reds_r", len(biz_counts))
bars = ax.barh(biz_counts["crime_type"][::-1],
               biz_counts["count"][::-1], color=colors[::-1], edgecolor="white")
for bar, val in zip(bars, biz_counts["count"][::-1]):
    ax.text(bar.get_width() + 500, bar.get_y() + bar.get_height()/2,
            f"{val:,}", va="center", fontsize=9)
ax.set_title("Business-Relevant Crime Types (2021-2026)", fontsize=14, fontweight="bold")
ax.set_xlabel("Number of Crimes")
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x/1000)}K"))
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "01_business_crime_types.png"), dpi=150, bbox_inches="tight")
plt.close()
print("   Saved: 01_business_crime_types.png")


# ── PLOT 2: Hourly risk calendar (best vs worst hours) ───────
print("Plot 2: Hourly risk calendar...")
hourly_risk = biz.groupby("hour").size().reset_index(name="count")
max_c = hourly_risk["count"].max()
min_c = hourly_risk["count"].min()
hourly_risk["risk_level"] = hourly_risk["count"].apply(
    lambda x: "HIGH RISK" if x > max_c * 0.7
    else "MEDIUM RISK" if x > max_c * 0.4
    else "LOW RISK"
)
risk_colors = {"HIGH RISK": "#e74c3c", "MEDIUM RISK": "#e67e22", "LOW RISK": "#2ecc71"}

fig, ax = plt.subplots(figsize=(14, 6))
colors = [risk_colors[r] for r in hourly_risk["risk_level"]]
bars = ax.bar(hourly_risk["hour"], hourly_risk["count"],
              color=colors, edgecolor="white", width=0.8)
ax.set_title("Business Risk by Hour of Day\n(Green=Safe to operate | Orange=Caution | Red=High Risk)",
             fontsize=13, fontweight="bold")
ax.set_xlabel("Hour of Day (0=Midnight)")
ax.set_ylabel("Number of Business Crimes")
ax.set_xticks(range(0, 24))
ax.set_xticklabels([f"{h}:00" for h in range(24)], rotation=45, ha="right", fontsize=8)
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x/1000)}K"))

from matplotlib.patches import Patch
ax.legend(handles=[Patch(color="#2ecc71", label="Low Risk"),
                   Patch(color="#e67e22", label="Medium Risk"),
                   Patch(color="#e74c3c", label="High Risk")])
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "02_hourly_risk_calendar.png"), dpi=150, bbox_inches="tight")
plt.close()
print("   Saved: 02_hourly_risk_calendar.png")


# ── PLOT 3: Daily risk — best vs worst days ──────────────────
print("Plot 3: Daily risk...")
daily_risk = biz.groupby("dayofweek").size().reindex(day_order).reset_index(name="count")
max_d = daily_risk["count"].max()
daily_risk["risk"] = daily_risk["count"].apply(
    lambda x: "#e74c3c" if x > max_d * 0.7
    else "#e67e22" if x > max_d * 0.5
    else "#2ecc71"
)

fig, ax = plt.subplots(figsize=(11, 5))
bars = ax.bar(daily_risk["dayofweek"], daily_risk["count"],
              color=daily_risk["risk"], edgecolor="white")
for bar, val in zip(bars, daily_risk["count"]):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 200,
            f"{val:,}", ha="center", va="bottom", fontsize=9)
ax.set_title("Business Crime Risk by Day of Week", fontsize=14, fontweight="bold")
ax.set_xlabel("Day")
ax.set_ylabel("Number of Business Crimes")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x/1000)}K"))
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "03_daily_risk.png"), dpi=150, bbox_inches="tight")
plt.close()
print("   Saved: 03_daily_risk.png")


# ── PLOT 4: Theft & robbery by location type ────────────────
print("Plot 4: Crime by location type...")
theft_rob = df[df["primary_type"].isin(["THEFT","ROBBERY","BURGLARY"])]
loc_counts = theft_rob["location_description"].value_counts().head(15).reset_index()
loc_counts.columns = ["location","count"]

fig, ax = plt.subplots(figsize=(12, 7))
colors = sns.color_palette("OrRd", len(loc_counts))[::-1]
bars = ax.barh(loc_counts["location"][::-1],
               loc_counts["count"][::-1], color=colors, edgecolor="white")
for bar, val in zip(bars, loc_counts["count"][::-1]):
    ax.text(bar.get_width() + 200, bar.get_y() + bar.get_height()/2,
            f"{val:,}", va="center", fontsize=9)
ax.set_title("Top 15 Locations for Theft, Robbery & Burglary", fontsize=14, fontweight="bold")
ax.set_xlabel("Number of Crimes")
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x/1000)}K"))
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "04_crime_by_location_type.png"), dpi=150, bbox_inches="tight")
plt.close()
print("   Saved: 04_crime_by_location_type.png")


# ── PLOT 5: Monthly business crime trend ─────────────────────
print("Plot 5: Monthly business crime trend...")
monthly = biz.groupby("month").size().reindex(month_order).reset_index(name="count")

fig, ax = plt.subplots(figsize=(13, 5))
ax.fill_between(range(len(month_order)), monthly["count"], alpha=0.3, color="coral")
ax.plot(range(len(month_order)), monthly["count"],
        color="coral", linewidth=2.5, marker="o", markersize=6)
ax.set_xticks(range(len(month_order)))
ax.set_xticklabels(month_order, rotation=30, ha="right")
ax.set_title("Monthly Business Crime Trend", fontsize=14, fontweight="bold")
ax.set_ylabel("Number of Crimes")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x/1000)}K"))
peak_m = monthly.loc[monthly["count"].idxmax(), "month"]
ax.axvline(month_order.index(peak_m), color="red", linestyle="--",
           linewidth=1.5, label=f"Peak: {peak_m}")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "05_monthly_business_crime.png"), dpi=150, bbox_inches="tight")
plt.close()
print("   Saved: 05_monthly_business_crime.png")


# ── PLOT 6: Business safety recommendation card ──────────────
print("Plot 6: Safety recommendation card...")
safest_hour  = hourly_risk.loc[hourly_risk["count"].idxmin(), "hour"]
riskiest_hour= hourly_risk.loc[hourly_risk["count"].idxmax(), "hour"]
safest_day   = daily_risk.loc[daily_risk["count"].idxmin(), "dayofweek"]
riskiest_day = daily_risk.loc[daily_risk["count"].idxmax(), "dayofweek"]
safest_month = monthly.loc[monthly["count"].idxmin(), "month"]
top_location = loc_counts.iloc[0]["location"]

recommendations = [
    ("✅ Safest Hour to Operate",  f"{safest_hour}:00 - {safest_hour+1}:00",       "#D5F5E3", "#1E8449"),
    ("⚠️ Riskiest Hour",          f"{riskiest_hour}:00 - {riskiest_hour+1}:00",    "#FADBD8", "#922B21"),
    ("✅ Safest Day",              safest_day,                                       "#D5F5E3", "#1E8449"),
    ("⚠️ Riskiest Day",           riskiest_day,                                     "#FADBD8", "#922B21"),
    ("✅ Safest Month",            safest_month,                                     "#D5F5E3", "#1E8449"),
    ("⚠️ Most Targeted Location", top_location,                                     "#FADBD8", "#922B21"),
]

fig, axes = plt.subplots(2, 3, figsize=(15, 7))
axes = axes.flatten()
for i, (title, value, bg, fg) in enumerate(recommendations):
    axes[i].set_facecolor(bg)
    axes[i].text(0.5, 0.60, value,  transform=axes[i].transAxes,
                 ha="center", va="center", fontsize=18, fontweight="bold", color=fg)
    axes[i].text(0.5, 0.28, title,  transform=axes[i].transAxes,
                 ha="center", va="center", fontsize=10, color="#555")
    for spine in axes[i].spines.values():
        spine.set_visible(False)
    axes[i].set_xticks([])
    axes[i].set_yticks([])
fig.suptitle("Business Safety Recommendations — Chicago (2021-2026)",
             fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "06_business_safety_recommendations.png"),
            dpi=150, bbox_inches="tight")
plt.close()
print("   Saved: 06_business_safety_recommendations.png")


# ── PRINT SUMMARY ────────────────────────────────────────────
print("\n" + "="*55)
print("STEP 6 SUMMARY — BUSINESS SAFETY ANALYSIS")
print("="*55)
print(f"  Total business crimes (2021-2026): {len(biz):,}")
print(f"  Most common business crime:        {biz_counts.iloc[0]['crime_type']}")
print(f"  Safest hour to operate:            {safest_hour}:00")
print(f"  Riskiest hour:                     {riskiest_hour}:00")
print(f"  Safest day:                        {safest_day}")
print(f"  Riskiest day:                      {riskiest_day}")
print(f"  Safest month:                      {safest_month}")
print(f"  Peak crime month:                  {peak_m}")
print(f"  Most targeted location:            {top_location}")
print("\n" + "="*55)
print("ALL OUTPUTS SAVED TO:")
print(f"  {OUTPUT_DIR}")
print("="*55)
print("\nStep 6 COMPLETE.")
