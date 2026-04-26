import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import os
import warnings
warnings.filterwarnings("ignore")

FILE_PATH  = "/Users/devarshi/Desktop/PROJECTS/Crimes_-_2001_to_Present_20260421-2.csv"
OUTPUT_DIR = "/Users/devarshi/Desktop/PROJECTS/step5_outputs"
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
print(f"Done. {len(df):,} rows loaded.")

# Use last 5 years for relevance
df = df[df["year"] >= 2021].copy()
df = df[df["district"] > 0].copy()
print(f"Using {len(df):,} records from 2021-2026.")


# ── PLOT 1: District x Hour heatmap ─────────────────────────
print("Plot 1: District x Hour heatmap...")
pivot_dh = df.pivot_table(index="district", columns="hour",
                           values="year", aggfunc="count", fill_value=0)
pivot_dh.index = pivot_dh.index.astype(int)
pivot_dh = pivot_dh.sort_index()

fig, ax = plt.subplots(figsize=(20, 10))
sns.heatmap(pivot_dh, cmap="YlOrRd", ax=ax,
            linewidths=0.3, cbar_kws={"label": "Crime Count"},
            fmt=",", annot=False)
ax.set_title("Crime Count by District x Hour of Day\n(Darker = More Crimes = More Patrols Needed)",
             fontsize=14, fontweight="bold")
ax.set_xlabel("Hour of Day (0=Midnight, 12=Noon)")
ax.set_ylabel("District Number")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "01_district_hour_heatmap.png"), dpi=150, bbox_inches="tight")
plt.close()
print("   Saved: 01_district_hour_heatmap.png")


# ── PLOT 2: District x Day of week heatmap ──────────────────
print("Plot 2: District x Day heatmap...")
day_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
pivot_dd  = df.pivot_table(index="district", columns="dayofweek",
                            values="year", aggfunc="count", fill_value=0)
pivot_dd  = pivot_dd.reindex(columns=day_order)
pivot_dd.index = pivot_dd.index.astype(int)
pivot_dd  = pivot_dd.sort_index()

fig, ax = plt.subplots(figsize=(14, 10))
sns.heatmap(pivot_dd, cmap="Blues", ax=ax,
            linewidths=0.3, cbar_kws={"label": "Crime Count"},
            annot=True, fmt=",")
ax.set_title("Crime Count by District x Day of Week", fontsize=14, fontweight="bold")
ax.set_xlabel("Day of Week")
ax.set_ylabel("District Number")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "02_district_day_heatmap.png"), dpi=150, bbox_inches="tight")
plt.close()
print("   Saved: 02_district_day_heatmap.png")


# ── PLOT 3: Peak hours per district (top 5 districts) ───────
print("Plot 3: Peak hours per district...")
top5_dist = df["district"].value_counts().head(5).index.tolist()
fig, axes = plt.subplots(1, 5, figsize=(20, 5), sharey=True)
for i, dist in enumerate(top5_dist):
    sub = df[df["district"] == dist]
    hourly = sub.groupby("hour").size().reset_index(name="count")
    axes[i].fill_between(hourly["hour"], hourly["count"], alpha=0.4, color="coral")
    axes[i].plot(hourly["hour"], hourly["count"], color="coral", linewidth=2)
    peak = hourly.loc[hourly["count"].idxmax(), "hour"]
    axes[i].axvline(peak, color="red", linestyle="--", linewidth=1.5)
    axes[i].set_title(f"District {int(dist)}\nPeak: {peak}:00", fontsize=10, fontweight="bold")
    axes[i].set_xlabel("Hour")
    axes[i].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x/1000)}K"))
    if i == 0:
        axes[i].set_ylabel("Crimes")
plt.suptitle("Peak Crime Hours — Top 5 Busiest Districts", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "03_peak_hours_top5_districts.png"), dpi=150, bbox_inches="tight")
plt.close()
print("   Saved: 03_peak_hours_top5_districts.png")


# ── PLOT 4: Crimes by shift (Morning/Afternoon/Night) ────────
print("Plot 4: Crimes by shift...")
def assign_shift(h):
    if 6 <= h < 14:  return "Morning (6am-2pm)"
    elif 14 <= h < 22: return "Afternoon (2pm-10pm)"
    else:              return "Night (10pm-6am)"

df["shift"] = df["hour"].apply(assign_shift)
shift_dist  = df.groupby(["district","shift"]).size().reset_index(name="count")
shift_order = ["Morning (6am-2pm)","Afternoon (2pm-10pm)","Night (10pm-6am)"]
shift_colors = {"Morning (6am-2pm)":"#f39c12",
                "Afternoon (2pm-10pm)":"#e74c3c",
                "Night (10pm-6am)":"#2c3e50"}

fig, ax = plt.subplots(figsize=(16, 7))
bottom = None
districts = sorted(shift_dist["district"].unique())
x = range(len(districts))
for shift in shift_order:
    vals = []
    for d in districts:
        row = shift_dist[(shift_dist["district"]==d) & (shift_dist["shift"]==shift)]
        vals.append(row["count"].values[0] if len(row) > 0 else 0)
    if bottom is None:
        ax.bar(x, vals, label=shift, color=shift_colors[shift], edgecolor="white")
        bottom = vals
    else:
        ax.bar(x, vals, bottom=bottom, label=shift,
               color=shift_colors[shift], edgecolor="white")
        bottom = [b + v for b, v in zip(bottom, vals)]

ax.set_xticks(list(x))
ax.set_xticklabels([str(int(d)) for d in districts], rotation=0)
ax.set_title("Crime Distribution by Shift per District", fontsize=14, fontweight="bold")
ax.set_xlabel("District")
ax.set_ylabel("Number of Crimes")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x/1000)}K"))
ax.legend(title="Shift")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "04_crimes_by_shift_district.png"), dpi=150, bbox_inches="tight")
plt.close()
print("   Saved: 04_crimes_by_shift_district.png")


# ── PLOT 5: Weekend vs Weekday by district ───────────────────
print("Plot 5: Weekend vs Weekday...")
df["is_weekend"] = df["dayofweek"].isin(["Saturday","Sunday"])
wk = df.groupby(["district","is_weekend"]).size().reset_index(name="count")
wk["type"] = wk["is_weekend"].map({True:"Weekend", False:"Weekday"})

fig, ax = plt.subplots(figsize=(16, 6))
weekday = wk[wk["type"]=="Weekday"].sort_values("district")
weekend = wk[wk["type"]=="Weekend"].sort_values("district")
x = range(len(weekday))
width = 0.4
ax.bar([i - width/2 for i in x], weekday["count"], width=width,
       label="Weekday", color="steelblue", edgecolor="white")
ax.bar([i + width/2 for i in x], weekend["count"], width=width,
       label="Weekend", color="coral", edgecolor="white")
ax.set_xticks(list(x))
ax.set_xticklabels([str(int(d)) for d in weekday["district"]], rotation=0)
ax.set_title("Weekday vs Weekend Crimes by District", fontsize=14, fontweight="bold")
ax.set_xlabel("District")
ax.set_ylabel("Number of Crimes")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x/1000)}K"))
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "05_weekday_vs_weekend.png"), dpi=150, bbox_inches="tight")
plt.close()
print("   Saved: 05_weekday_vs_weekend.png")


# ── PLOT 6: Patrol recommendation table ─────────────────────
print("Plot 6: Patrol recommendation table...")
rec = df.groupby("district").agg(
    total_crimes = ("year","count"),
    peak_hour    = ("hour", lambda x: x.value_counts().idxmax()),
    peak_day     = ("dayofweek", lambda x: x.value_counts().idxmax()),
    peak_shift   = ("shift", lambda x: x.value_counts().idxmax()),
    arrest_rate  = ("arrest","mean")
).reset_index()
rec["arrest_rate"]  = (rec["arrest_rate"] * 100).round(1)
rec["district"]     = rec["district"].astype(int)
rec["priority"]     = pd.qcut(rec["total_crimes"], q=3,
                               labels=["Low Priority","Medium Priority","High Priority"])
rec = rec.sort_values("total_crimes", ascending=False).reset_index(drop=True)

fig, ax = plt.subplots(figsize=(16, 8))
ax.axis("off")
table_data = [["District","Total Crimes","Peak Hour","Peak Day","Peak Shift","Arrest %","Priority"]]
row_colors = []
priority_colors = {"High Priority":"#FADBD8","Medium Priority":"#FDEBD0","Low Priority":"#D5F5E3"}
for _, row in rec.iterrows():
    table_data.append([
        str(int(row["district"])),
        f"{int(row['total_crimes']):,}",
        f"{int(row['peak_hour'])}:00",
        row["peak_day"][:3],
        row["peak_shift"].split("(")[0].strip(),
        f"{row['arrest_rate']}%",
        str(row["priority"])
    ])
    row_colors.append([priority_colors[str(row["priority"])]] * 7)

table = ax.table(cellText=table_data[1:], colLabels=table_data[0],
                 cellLoc="center", loc="center",
                 cellColours=row_colors)
table.auto_set_font_size(False)
table.set_fontsize(9)
table.scale(1, 1.5)
for j in range(7):
    table[0, j].set_facecolor("#2C3E50")
    table[0, j].set_text_props(color="white", fontweight="bold")
ax.set_title("Police Patrol Deployment Recommendations by District",
             fontsize=13, fontweight="bold", pad=20)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "06_patrol_recommendations.png"), dpi=150, bbox_inches="tight")
plt.close()
print("   Saved: 06_patrol_recommendations.png")

# Save recommendations to CSV
rec.to_csv(os.path.join(OUTPUT_DIR, "patrol_recommendations.csv"), index=False)
print("   Saved: patrol_recommendations.csv")


# ── PRINT SUMMARY ────────────────────────────────────────────
print("\n" + "="*55)
print("STEP 5 SUMMARY — RESOURCE DEPLOYMENT ANALYSIS")
print("="*55)
print(f"  Records analysed (2021-2026): {len(df):,}")
print(f"  Districts covered:            {df['district'].nunique()}")
print(f"\n  TOP 5 HIGH PRIORITY DISTRICTS:")
for _, row in rec[rec["priority"]=="High Priority"].head(5).iterrows():
    print(f"    District {int(row['district']):>3} | {int(row['total_crimes']):>7,} crimes | Peak: {int(row['peak_hour'])}:00 on {row['peak_day'][:3]}")
print(f"\n  OVERALL PEAK HOUR:  {df['hour'].value_counts().idxmax()}:00")
print(f"  OVERALL PEAK DAY:   {df['dayofweek'].value_counts().idxmax()}")
print(f"  OVERALL PEAK SHIFT: {df['shift'].value_counts().idxmax()}")
print("\n" + "="*55)
print("ALL OUTPUTS SAVED TO:")
print(f"  {OUTPUT_DIR}")
print("="*55)
print("\nStep 5 COMPLETE.")