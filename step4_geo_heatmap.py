import pandas as pd
import folium
from folium.plugins import HeatMap, MarkerCluster
import os
import warnings
warnings.filterwarnings("ignore")
 
FILE_PATH  = "/Users/devarshi/Desktop/PROJECTS/Crimes_-_2001_to_Present_20260421-2.csv"
OUTPUT_DIR = "/Users/devarshi/Desktop/PROJECTS/step4_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)
 
print("Loading data...")
df = pd.read_csv(FILE_PATH, low_memory=False)
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
df["date"] = pd.to_datetime(df["date"], errors="coerce")
df["year"] = df["date"].dt.year
 
# Use last 3 years for maps (faster + more relevant)
df_recent = df[df["year"] >= 2023].copy()
df_map    = df_recent.dropna(subset=["latitude","longitude"])
df_map    = df_map[(df_map["latitude"] > 41.6) & (df_map["latitude"] < 42.1)]
df_map    = df_map[(df_map["longitude"] > -87.9) & (df_map["longitude"] < -87.5)]
print(f"Using {len(df_map):,} recent records (2023-2026) for maps.")
 
 
# ── MAP 1: Full crime heatmap ────────────────────────────────
print("Map 1: Full crime heatmap...")
chicago_coords = [41.8781, -87.6298]
m1 = folium.Map(location=chicago_coords, zoom_start=11,
                tiles="CartoDB dark_matter")
 
heat_data = df_map[["latitude","longitude"]].values.tolist()
HeatMap(heat_data, radius=8, blur=10, max_zoom=13,
        gradient={"0.2":"blue","0.4":"cyan","0.6":"lime","0.8":"yellow","1.0":"red"}
        ).add_to(m1)
 
folium.TileLayer("CartoDB positron", name="Light Map").add_to(m1)
folium.LayerControl().add_to(m1)
 
title_html = """
<div style="position:fixed;top:10px;left:50%;transform:translateX(-50%);
            background:rgba(0,0,0,0.7);color:white;padding:10px 20px;
            border-radius:8px;font-size:16px;font-weight:bold;z-index:1000;">
    Chicago Crime Heatmap (2023-2026)
</div>"""
m1.get_root().html.add_child(folium.Element(title_html))
 
path1 = os.path.join(OUTPUT_DIR, "01_crime_heatmap.html")
m1.save(path1)
print(f"   Saved: 01_crime_heatmap.html")
 
 
# ── MAP 2: Heatmap by crime type (top 5) ────────────────────
print("Map 2: Heatmap by crime type...")
top5_types = df_map["primary_type"].value_counts().head(5).index.tolist()
type_colors = {
    top5_types[0]: "red",
    top5_types[1]: "blue",
    top5_types[2]: "green",
    top5_types[3]: "orange",
    top5_types[4]: "purple",
}
 
m2 = folium.Map(location=chicago_coords, zoom_start=11, tiles="CartoDB positron")
 
for crime_type, color in type_colors.items():
    layer = folium.FeatureGroup(name=crime_type)
    subset = df_map[df_map["primary_type"] == crime_type].head(3000)
    heat   = subset[["latitude","longitude"]].values.tolist()
    HeatMap(heat, radius=10, blur=12,
            gradient={"0.4": color, "1.0": color}).add_to(layer)
    layer.add_to(m2)
 
folium.LayerControl(collapsed=False).add_to(m2)
 
title2 = """
<div style="position:fixed;top:10px;left:50%;transform:translateX(-50%);
            background:rgba(255,255,255,0.9);color:#333;padding:10px 20px;
            border-radius:8px;font-size:14px;font-weight:bold;z-index:1000;
            box-shadow:0 2px 6px rgba(0,0,0,0.3);">
    Chicago Crime by Type — Toggle layers on/off
</div>"""
m2.get_root().html.add_child(folium.Element(title2))
 
path2 = os.path.join(OUTPUT_DIR, "02_heatmap_by_crime_type.html")
m2.save(path2)
print(f"   Saved: 02_heatmap_by_crime_type.html")
 
 
# ── MAP 3: Arrest vs No Arrest locations ────────────────────
print("Map 3: Arrest vs No Arrest map...")
m3 = folium.Map(location=chicago_coords, zoom_start=11, tiles="CartoDB positron")
 
sample = df_map.sample(min(8000, len(df_map)), random_state=42)
 
arrested     = folium.FeatureGroup(name="Arrested (Green)")
not_arrested = folium.FeatureGroup(name="Not Arrested (Red)")
 
for _, row in sample[sample["arrest"] == True].iterrows():
    folium.CircleMarker(
        location=[row["latitude"], row["longitude"]],
        radius=3, color="green", fill=True, fill_opacity=0.5,
        popup=folium.Popup(f"{row['primary_type']}", max_width=150)
    ).add_to(arrested)
 
for _, row in sample[sample["arrest"] == False].head(4000).iterrows():
    folium.CircleMarker(
        location=[row["latitude"], row["longitude"]],
        radius=3, color="red", fill=True, fill_opacity=0.3,
        popup=folium.Popup(f"{row['primary_type']}", max_width=150)
    ).add_to(not_arrested)
 
arrested.add_to(m3)
not_arrested.add_to(m3)
folium.LayerControl(collapsed=False).add_to(m3)
 
title3 = """
<div style="position:fixed;top:10px;left:50%;transform:translateX(-50%);
            background:rgba(255,255,255,0.9);color:#333;padding:10px 20px;
            border-radius:8px;font-size:14px;font-weight:bold;z-index:1000;
            box-shadow:0 2px 6px rgba(0,0,0,0.3);">
    Arrested (Green) vs Not Arrested (Red)
</div>"""
m3.get_root().html.add_child(folium.Element(title3))
 
path3 = os.path.join(OUTPUT_DIR, "03_arrest_vs_no_arrest_map.html")
m3.save(path3)
print(f"   Saved: 03_arrest_vs_no_arrest_map.html")
 
 
# ── MAP 4: Domestic crime hotspots ──────────────────────────
print("Map 4: Domestic crime hotspots...")
m4 = folium.Map(location=chicago_coords, zoom_start=11,
                tiles="CartoDB dark_matter")
 
domestic_df = df_map[df_map["domestic"] == True]
heat_dom    = domestic_df[["latitude","longitude"]].values.tolist()
HeatMap(heat_dom, radius=10, blur=12,
        gradient={"0.2":"purple","0.5":"orange","1.0":"red"}).add_to(m4)
 
title4 = """
<div style="position:fixed;top:10px;left:50%;transform:translateX(-50%);
            background:rgba(0,0,0,0.7);color:white;padding:10px 20px;
            border-radius:8px;font-size:14px;font-weight:bold;z-index:1000;">
    Domestic Crime Hotspots (2023-2026)
</div>"""
m4.get_root().html.add_child(folium.Element(title4))
 
path4 = os.path.join(OUTPUT_DIR, "04_domestic_crime_hotspots.html")
m4.save(path4)
print(f"   Saved: 04_domestic_crime_hotspots.html")
 
 
# ── OPEN ALL MAPS IN BROWSER ─────────────────────────────────
print("\nOpening maps in browser...")
import subprocess
for f in ["01_crime_heatmap.html", "02_heatmap_by_crime_type.html",
          "03_arrest_vs_no_arrest_map.html", "04_domestic_crime_hotspots.html"]:
    subprocess.run(["open", os.path.join(OUTPUT_DIR, f)])
 
 
# ── PRINT SUMMARY ────────────────────────────────────────────
print("\n" + "="*55)
print("STEP 4 SUMMARY — GEO HEATMAPS")
print("="*55)
print(f"  Records used (2023-2026):  {len(df_map):,}")
print(f"  Top crime type:            {top5_types[0]}")
print(f"  Arrest rate (recent):      {df_map['arrest'].mean()*100:.1f}%")
print(f"  Domestic crimes (recent):  {df_map['domestic'].mean()*100:.1f}%")
print(f"\n  4 INTERACTIVE MAPS SAVED:")
print(f"  01_crime_heatmap.html")
print(f"  02_heatmap_by_crime_type.html")
print(f"  03_arrest_vs_no_arrest_map.html")
print(f"  04_domestic_crime_hotspots.html")
print("\n" + "="*55)
print("ALL OUTPUTS SAVED TO:")
print(f"  {OUTPUT_DIR}")
print("="*55)
print("\nStep 4 COMPLETE.")