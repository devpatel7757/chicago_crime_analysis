import pandas as pd
import os
import warnings
warnings.filterwarnings("ignore")

FILE_PATH  = "/Users/devarshi/Desktop/PROJECTS/Crimes_-_2001_to_Present_20260421-2.csv"
OUTPUT_DIR = "/Users/devarshi/Desktop/PROJECTS"

print("Loading data...")
df = pd.read_csv(FILE_PATH, low_memory=False)
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
df["date"]      = pd.to_datetime(df["date"], errors="coerce")
df["year"]      = df["date"].dt.year
df["month"]     = df["date"].dt.month
df["month_name"]= df["date"].dt.month_name()
df["hour"]      = df["date"].dt.hour
df["dayofweek"] = df["date"].dt.day_name()
df["quarter"]   = df["date"].dt.quarter
df["is_weekend"]= df["dayofweek"].isin(["Saturday","Sunday"]).astype(int)
df["is_night"]  = df["hour"].apply(lambda h: 1 if (h >= 20 or h < 6) else 0)

# Severity mapping
SEVERITY = {
    "HOMICIDE": 10, "CRIMINAL SEXUAL ASSAULT": 9,
    "ROBBERY": 8,   "ASSAULT": 7, "BATTERY": 6,
    "BURGLARY": 6,  "MOTOR VEHICLE THEFT": 5,
    "ARSON": 5,     "THEFT": 4,   "CRIMINAL DAMAGE": 3,
    "NARCOTICS": 3, "FRAUD": 2,   "OTHER OFFENSE": 2,
}
df["severity_score"] = df["primary_type"].map(SEVERITY).fillna(1)

# Keep only needed columns
cols = [
    "year", "month", "month_name", "hour", "dayofweek",
    "quarter", "is_weekend", "is_night",
    "primary_type", "description", "location_description",
    "arrest", "domestic", "beat", "district",
    "ward", "community_area", "fbi_code",
    "latitude", "longitude", "severity_score"
]
cols = [c for c in cols if c in df.columns]
df = df[cols].copy()

# Clean text
df["primary_type"]          = df["primary_type"].str.strip().str.upper()
df["location_description"]  = df["location_description"].str.strip().str.upper()
df["arrest"]                = df["arrest"].astype(int)
df["domestic"]              = df["domestic"].astype(int)
df = df[(df["year"] >= 2001) & (df["year"] <= 2025)]
df = df[df["district"] > 0]
df = df.dropna(subset=["latitude","longitude"])
df = df[(df["latitude"] > 41.6) & (df["latitude"] < 42.1)]

print(f"Total rows after cleaning: {len(df):,}")

# ── FILE 1: Full dataset (all years) ────────────────────────
out1 = os.path.join(OUTPUT_DIR, "tableau_chicago_crime_full.csv")
df.to_csv(out1, index=False)
print(f"Saved full dataset: {out1}  ({os.path.getsize(out1)/1e6:.0f} MB)")

# ── FILE 2: Recent 5 years (faster for Tableau) ─────────────
df_recent = df[df["year"] >= 2021].copy()
out2 = os.path.join(OUTPUT_DIR, "tableau_chicago_crime_recent.csv")
df_recent.to_csv(out2, index=False)
print(f"Saved recent dataset: {out2}  ({os.path.getsize(out2)/1e6:.0f} MB)")

# ── FILE 3: Yearly summary (for trend charts) ───────────────
yearly = df.groupby("year").agg(
    total_crimes  = ("arrest","count"),
    total_arrests = ("arrest","sum"),
    domestic_crimes = ("domestic","sum")
).reset_index()
yearly["arrest_rate"]   = (yearly["total_arrests"]  / yearly["total_crimes"] * 100).round(2)
yearly["domestic_rate"] = (yearly["domestic_crimes"]/ yearly["total_crimes"] * 100).round(2)
yearly["pct_change"]    = yearly["total_crimes"].pct_change().mul(100).round(2)
out3 = os.path.join(OUTPUT_DIR, "tableau_yearly_summary.csv")
yearly.to_csv(out3, index=False)
print(f"Saved yearly summary: {out3}")

# ── FILE 4: District summary ─────────────────────────────────
district = df.groupby("district").agg(
    total_crimes  = ("arrest","count"),
    total_arrests = ("arrest","sum"),
    domestic_crimes = ("domestic","sum"),
    avg_severity  = ("severity_score","mean")
).reset_index()
district["arrest_rate"] = (district["total_arrests"]/district["total_crimes"]*100).round(2)
district["district"]    = district["district"].astype(int)
out4 = os.path.join(OUTPUT_DIR, "tableau_district_summary.csv")
district.to_csv(out4, index=False)
print(f"Saved district summary: {out4}")

# ── FILE 5: Crime type summary ───────────────────────────────
crime_type = df.groupby(["primary_type","year"]).agg(
    total = ("arrest","count"),
    arrests = ("arrest","sum")
).reset_index()
crime_type["arrest_rate"] = (crime_type["arrests"]/crime_type["total"]*100).round(2)
out5 = os.path.join(OUTPUT_DIR, "tableau_crime_type_summary.csv")
crime_type.to_csv(out5, index=False)
print(f"Saved crime type summary: {out5}")

print("\n" + "="*55)
print("TABLEAU DATA PREPARATION COMPLETE!")
print("="*55)
print("Files saved to your PROJECTS folder:")
print("  1. tableau_chicago_crime_full.csv    (all years)")
print("  2. tableau_chicago_crime_recent.csv  (2021-2025, use this first)")
print("  3. tableau_yearly_summary.csv        (year trends)")
print("  4. tableau_district_summary.csv      (district KPIs)")
print("  5. tableau_crime_type_summary.csv    (crime types)")
print("\nNow open Tableau and connect to these files!")
print("="*55)
