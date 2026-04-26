import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import numpy as np
import os
import warnings
warnings.filterwarnings("ignore")

FILE_PATH  = "/Users/devarshi/Desktop/PROJECTS/Crimes_-_2001_to_Present_20260421-2.csv"
OUTPUT_DIR = "/Users/devarshi/Desktop/PROJECTS/step9_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)

print("Loading data...")
df = pd.read_csv(FILE_PATH, low_memory=False)
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
df["date"]  = pd.to_datetime(df["date"], errors="coerce")
df["year"]  = df["date"].dt.year
df = df[df["community_area"] > 0].copy()
print(f"Done. {len(df):,} rows loaded.")

# Crime severity weights
SEVERITY = {
    "HOMICIDE":              10,
    "CRIMINAL SEXUAL ASSAULT": 9,
    "ROBBERY":               8,
    "ASSAULT":               7,
    "BATTERY":               6,
    "BURGLARY":              6,
    "MOTOR VEHICLE THEFT":   5,
    "ARSON":                 5,
    "THEFT":                 4,
    "CRIMINAL DAMAGE":       3,
    "NARCOTICS":             3,
    "FRAUD":                 2,
    "OTHER OFFENSE":         2,
}
df["severity"] = df["primary_type"].map(SEVERITY).fillna(1)


# ── BUILD RISK INDEX ─────────────────────────────────────────
print("Building risk index...")
area = df.groupby("community_area").agg(
    total_crimes    = ("arrest",   "count"),
    total_arrests   = ("arrest",   "sum"),
    domestic_crimes = ("domestic", "sum"),
    avg_severity    = ("severity", "mean"),
    weighted_crimes = ("severity", "sum"),
).reset_index()

# Recent trend (last 3 years vs previous 3)
recent = df[df["year"] >= df["year"].max()-2].groupby("community_area").size().reset_index(name="recent_crimes")
older  = df[df["year"].between(df["year"].max()-5, df["year"].max()-3)].groupby("community_area").size().reset_index(name="older_crimes")
trend  = recent.merge(older, on="community_area", how="left").fillna(0)
trend["trend_pct"] = ((trend["recent_crimes"] - trend["older_crimes"]) /
                       trend["older_crimes"].replace(0,1) * 100).round(1)
area = area.merge(trend[["community_area","trend_pct"]], on="community_area", how="left")

# Normalize each component 0-100
def normalize(s, invert=False):
    mn, mx = s.min(), s.max()
    n = (s - mn) / (mx - mn) * 100
    return (100 - n) if invert else n

area["score_volume"]   = normalize(area["total_crimes"],    invert=True)
area["score_severity"] = normalize(area["weighted_crimes"], invert=True)
area["score_arrest"]   = normalize(area["total_arrests"] / area["total_crimes"], invert=False)
area["score_domestic"] = normalize(area["domestic_crimes"] / area["total_crimes"], invert=True)
area["score_trend"]    = normalize(area["trend_pct"],        invert=True)

# Weighted composite risk index
area["risk_index"] = (
    area["score_volume"]   * 0.30 +
    area["score_severity"] * 0.25 +
    area["score_arrest"]   * 0.20 +
    area["score_domestic"] * 0.15 +
    area["score_trend"]    * 0.10
).round(1)

# Normalize final score to 0-100
area["risk_index"] = normalize(area["risk_index"], invert=False)
area["arrest_rate"] = (area["total_arrests"] / area["total_crimes"] * 100).round(1)

# Risk tier
def risk_tier(score):
    if score >= 70:   return "LOW RISK"
    elif score >= 40: return "MEDIUM RISK"
    else:             return "HIGH RISK"

area["risk_tier"]  = area["risk_index"].apply(risk_tier)
area = area.sort_values("risk_index", ascending=False).reset_index(drop=True)
area["rank"] = area.index + 1

tier_colors = {"LOW RISK":"#2ecc71","MEDIUM RISK":"#e67e22","HIGH RISK":"#e74c3c"}


# ── PLOT 1: Full risk index bar chart ───────────────────────
print("Plot 1: Full risk index...")
fig, ax = plt.subplots(figsize=(18, 8))
colors = [tier_colors[t] for t in area["risk_tier"]]
ax.bar(area["community_area"].astype(int).astype(str),
       area["risk_index"], color=colors, edgecolor="white", width=0.8)
ax.set_title("Neighborhood Risk Index — All 77 Community Areas\n(Higher = Safer)",
             fontsize=14, fontweight="bold")
ax.set_xlabel("Community Area Number")
ax.set_ylabel("Risk Index Score (0-100)")
ax.set_xticklabels(area["community_area"].astype(int).astype(str), rotation=90, fontsize=7)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=v, label=k) for k, v in tier_colors.items()])
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "01_full_risk_index.png"), dpi=150, bbox_inches="tight")
plt.close()
print("   Saved: 01_full_risk_index.png")


# ── PLOT 2: Top 15 safest areas ─────────────────────────────
print("Plot 2: Top 15 safest...")
top15 = area.head(15)
fig, ax = plt.subplots(figsize=(12, 7))
bars = ax.barh(top15["community_area"].astype(int).astype(str)[::-1],
               top15["risk_index"][::-1], color="#2ecc71", edgecolor="white")
for bar, val in zip(bars, top15["risk_index"][::-1]):
    ax.text(bar.get_width()+0.5, bar.get_y()+bar.get_height()/2,
            f"{val:.0f}", va="center", fontsize=9, fontweight="bold")
ax.set_title("Top 15 Safest Areas (Best for Investment/Living)",
             fontsize=13, fontweight="bold")
ax.set_xlabel("Risk Index Score (higher = safer)")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "02_top15_safest.png"), dpi=150, bbox_inches="tight")
plt.close()
print("   Saved: 02_top15_safest.png")


# ── PLOT 3: Top 15 highest risk areas ───────────────────────
print("Plot 3: Top 15 highest risk...")
bot15 = area.tail(15).sort_values("risk_index")
fig, ax = plt.subplots(figsize=(12, 7))
bars = ax.barh(bot15["community_area"].astype(int).astype(str),
               bot15["risk_index"], color="#e74c3c", edgecolor="white")
for bar, val in zip(bars, bot15["risk_index"]):
    ax.text(bar.get_width()+0.5, bar.get_y()+bar.get_height()/2,
            f"{val:.0f}", va="center", fontsize=9, fontweight="bold")
ax.set_title("Top 15 Highest Risk Areas (Avoid for Investment)",
             fontsize=13, fontweight="bold")
ax.set_xlabel("Risk Index Score (lower = more dangerous)")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "03_top15_highest_risk.png"), dpi=150, bbox_inches="tight")
plt.close()
print("   Saved: 03_top15_highest_risk.png")


# ── PLOT 4: Risk components radar comparison ────────────────
print("Plot 4: Risk components comparison...")
components = ["score_volume","score_severity","score_arrest","score_domestic","score_trend"]
labels     = ["Volume","Severity","Arrest Rate","Domestic","Trend"]

top3_safe = area.head(3)
top3_risk = area.tail(3)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, grp, title, color in [
    (axes[0], top3_safe, "Top 3 Safest Areas",     "#2ecc71"),
    (axes[1], top3_risk, "Top 3 Riskiest Areas",   "#e74c3c"),
]:
    x = np.arange(len(labels))
    width = 0.25
    for i, (_, row) in enumerate(grp.iterrows()):
        vals = [row[c] for c in components]
        ax.bar(x + i*width, vals, width=width,
               label=f"Area {int(row['community_area'])}", alpha=0.8)
    ax.set_xticks(x + width)
    ax.set_xticklabels(labels, rotation=15)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_ylabel("Score (0-100)")
    ax.set_ylim(0, 110)
    ax.legend(fontsize=8)
plt.suptitle("Risk Component Breakdown: Safest vs Riskiest Areas",
             fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "04_risk_components.png"), dpi=150, bbox_inches="tight")
plt.close()
print("   Saved: 04_risk_components.png")


# ── PLOT 5: Tier distribution ────────────────────────────────
print("Plot 5: Tier distribution...")
tier_counts = area["risk_tier"].value_counts()
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

axes[0].pie(tier_counts.values,
            labels=tier_counts.index,
            autopct="%1.1f%%",
            colors=[tier_colors[t] for t in tier_counts.index],
            startangle=90,
            wedgeprops={"edgecolor":"white","linewidth":2})
axes[0].set_title("Areas by Risk Tier", fontsize=12, fontweight="bold")

tier_stats = area.groupby("risk_tier")["total_crimes"].mean().reset_index()
bar_colors = [tier_colors[t] for t in tier_stats["risk_tier"]]
axes[1].bar(tier_stats["risk_tier"], tier_stats["total_crimes"],
            color=bar_colors, edgecolor="white")
axes[1].set_title("Avg Crimes per Area by Tier", fontsize=12, fontweight="bold")
axes[1].set_ylabel("Avg Total Crimes")
axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x/1000)}K"))
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "05_tier_distribution.png"), dpi=150, bbox_inches="tight")
plt.close()
print("   Saved: 05_tier_distribution.png")


# ── SAVE FULL RANKED TABLE ───────────────────────────────────
print("Saving ranked CSV...")
output_cols = ["rank","community_area","total_crimes","arrest_rate",
               "avg_severity","trend_pct","risk_index","risk_tier"]
area[output_cols].to_csv(os.path.join(OUTPUT_DIR, "neighborhood_risk_index.csv"), index=False)
print("   Saved: neighborhood_risk_index.csv")


# ── PRINT SUMMARY ────────────────────────────────────────────
print("\n" + "="*55)
print("STEP 9 SUMMARY — NEIGHBORHOOD RISK INDEX")
print("="*55)
print(f"  Total areas ranked:   {len(area)}")
print(f"  LOW RISK areas:       {(area['risk_tier']=='LOW RISK').sum()}")
print(f"  MEDIUM RISK areas:    {(area['risk_tier']=='MEDIUM RISK').sum()}")
print(f"  HIGH RISK areas:      {(area['risk_tier']=='HIGH RISK').sum()}")
print(f"\n  TOP 5 SAFEST (Best for real estate/investment):")
for _, r in area.head(5).iterrows():
    print(f"    Rank {int(r['rank'])}: Area {int(r['community_area'])} | Score {r['risk_index']:.0f} | {r['risk_tier']}")
print(f"\n  TOP 5 RISKIEST (Avoid for investment):")
for _, r in area.tail(5).sort_values("risk_index").iterrows():
    print(f"    Rank {int(r['rank'])}: Area {int(r['community_area'])} | Score {r['risk_index']:.0f} | {r['risk_tier']}")
print("\n" + "="*55)
print("ALL OUTPUTS SAVED TO:")
print(f"  {OUTPUT_DIR}")
print("="*55)
print("\nStep 9 COMPLETE. ")
