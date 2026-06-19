import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import folium
from folium.plugins import HeatMap
import ast
import warnings
warnings.filterwarnings('ignore')

# =============================================
# STEP 1: LOAD DATA
# =============================================
print("🚀 Loading data...")
# Replace 'your_file.csv' with your actual file path
df = pd.read_csv('jan to may police violation_anonymized791b166 (1).csv')
print(f"✅ Loaded {len(df)} rows with {len(df.columns)} columns.")

# =============================================
# STEP 2: CLEAN SPATIAL DATA (Lat/Lon)
# =============================================
print("\n🗺️  Cleaning spatial data...")

# Convert to numeric
df['latitude'] = pd.to_numeric(df['latitude'], errors='coerce')
df['longitude'] = pd.to_numeric(df['longitude'], errors='coerce')

# Drop rows with missing coordinates
df = df.dropna(subset=['latitude', 'longitude'])

# Filter to Bengaluru bounds (remove outliers like 42.9979)
df = df[(df['latitude'] >= 12.5) & (df['latitude'] <= 13.5)]
df = df[(df['longitude'] >= 77.3) & (df['longitude'] <= 77.9)]
print(f"✅ After spatial cleaning: {len(df)} rows remain.")

# =============================================
# STEP 3: CLEAN VIOLATION_TYPE (String Lists)
# =============================================
print("\n📋 Cleaning violation types...")

def parse_violations(val):
    if pd.isna(val):
        return []
    try:
        return ast.literal_eval(val)
    except:
        return []

df['violation_list'] = df['violation_type'].apply(parse_violations)
df['primary_violation'] = df['violation_list'].apply(lambda x: x[0] if len(x) > 0 else 'UNKNOWN')

def standardize_type(v):
    if 'UNKNOWN' in v:
        return 'UNKNOWN'
    if 'MAIN ROAD' in v or 'ROAD CROSSING' in v:
        return 'OBSTRUCTIVE'      # Worst – blocks moving traffic
    if 'WRONG PARKING' in v:
        return 'WRONG_PARKING'    # Medium
    if 'NO PARKING' in v:
        return 'NO_PARKING'       # General
    return 'OTHER'

df['standardized_type'] = df['primary_violation'].apply(standardize_type)
print(df['standardized_type'].value_counts())

# =============================================
# STEP 4: CLEAN CATEGORICAL COLUMNS
# =============================================
print("\n🏛️  Cleaning police stations & junctions...")

df['police_station'] = df['police_station'].fillna('UNKNOWN')
df['junction_name'] = df['junction_name'].fillna('No Junction')
df['is_junction'] = df['junction_name'].apply(lambda x: 1 if x not in ['No Junction', 'NULL', ''] else 0)

print(f"✅ {df['police_station'].nunique()} police stations, {df['is_junction'].sum()} junction-linked records.")

# =============================================
# STEP 5: FEATURE ENGINEERING – IMPACT SCORE
# =============================================
print("\n⚖️  Calculating Congestion Impact Score...")

def get_severity(v):
    if v == 'OBSTRUCTIVE':
        return 10
    elif v == 'WRONG_PARKING':
        return 5
    elif v == 'NO_PARKING':
        return 2
    else:
        return 1

df['severity_weight'] = df['standardized_type'].apply(get_severity)
df['impact_score'] = df['severity_weight'] * (1 + (2 * df['is_junction']))  # Junction gets 3x multiplier
print(f"✅ Impact Score range: {df['impact_score'].min()} to {df['impact_score'].max()}")

# =============================================
# STEP 5.5: PARSE DATETIME FOR ACTIVE DAYS
# =============================================
print("\n📅 Calculating daily intensity...")
df['created_datetime'] = pd.to_datetime(df['created_datetime'], errors='coerce')
# Drop rows where datetime is completely missing (should be very few)
df = df.dropna(subset=['created_datetime'])

# =============================================
# STEP 6: AGGREGATE WITH SPECIFIC METRICS (NEW!)
# =============================================
print("\n📊 Calculating Specific Congestion Index (SCI)...")

station_agg = df.groupby('police_station').agg(
    total_violations=('impact_score', 'count'),
    total_impact=('impact_score', 'sum'),
    total_severity=('severity_weight', 'sum'),
    junction_count=('is_junction', 'sum'),
    unique_locations=('latitude', 'nunique'),      # Approx unique GPS points
    active_days=('created_datetime', 'nunique')    # Number of distinct days
).reset_index()

# Handle division by zero (if active_days = 0, set to 1)
station_agg['active_days'] = station_agg['active_days'].replace(0, 1)
station_agg['unique_locations'] = station_agg['unique_locations'].replace(0, 1)

# --- Calculate Specific Factors ---
# 1. Daily Intensity (Violations per day)
station_agg['daily_intensity'] = station_agg['total_violations'] / station_agg['active_days']

# 2. Average Severity (Weighted average of severity weights)
station_agg['avg_severity'] = station_agg['total_severity'] / station_agg['total_violations']

# 3. Junction Dependency (% of violations at junctions)
station_agg['junction_ratio'] = station_agg['junction_count'] / station_agg['total_violations']

# 4. Spatial Density (Violations per unique GPS point)
station_agg['spatial_density'] = station_agg['total_violations'] / station_agg['unique_locations']

# --- Calculate Final Specific Congestion Index (SCI) ---
station_agg['specific_priority'] = (
    station_agg['daily_intensity'] * 
    station_agg['avg_severity'] * 
    (1 + station_agg['junction_ratio']) * 
    (1 + station_agg['spatial_density'] / 10)  # Normalize density factor
)

# Sort by the new specific score
station_agg = station_agg.sort_values('specific_priority', ascending=False)

# =============================================
# DISPLAY NEW RANKING
# =============================================
print("\n🏆 TOP 10 POLICE STATIONS (SPECIFIC CONGESTION INDEX):")
print(station_agg[['police_station', 'total_violations', 'daily_intensity', 
                   'avg_severity', 'junction_ratio', 'spatial_density', 
                   'specific_priority']].head(10))

# Save the detailed ranking
station_agg.to_csv('specific_enforcement_priority.csv', index=False)
print("💾 Saved: specific_enforcement_priority.csv")

# =============================================
# STEP 7: RANK JUNCTIONS (HIDDEN GEM)
# =============================================
print("\n🚦 Ranking Junctions by Impact...")

junction_df = df[df['is_junction'] == 1]
if len(junction_df) > 0:
    junction_ranking = junction_df.groupby('junction_name').agg(
        total_violations=('impact_score', 'count'),
        total_impact=('impact_score', 'sum'),
        avg_severity=('severity_weight', 'mean')
    ).reset_index().sort_values('total_impact', ascending=False)
    
    print("\n🚨 TOP 5 WORST JUNCTIONS:")
    print(junction_ranking.head(5))
    junction_ranking.to_csv('worst_junctions.csv', index=False)
    print("💾 Saved: worst_junctions.csv")
else:
    print("⚠️  No junction data found.")

# =============================================
# STEP 8: GENERATE HEATMAP (THE "WIN" MAP)
# =============================================
print("\n🔥 Generating Heatmap...")

# Use only high-severity violations for a cleaner map
severe_df = df[df['severity_weight'] >= 5]
heat_data = severe_df[['latitude', 'longitude', 'impact_score']].dropna().values.tolist()

if len(heat_data) > 0:
    m = folium.Map(location=[12.9716, 77.5946], zoom_start=12)
    HeatMap(heat_data, radius=15, blur=10, max_zoom=1,
            gradient={0.4: 'blue', 0.65: 'lime', 0.8: 'yellow', 1: 'red'}).add_to(m)
    m.save('bengaluru_parking_hotspots.html')
    print("💾 Saved: bengaluru_parking_hotspots.html (Open this in your browser)")
else:
    print("⚠️  Not enough severe violations to generate a heatmap.")

# =============================================
# STEP 9: BASIC STATISTICAL PLOTS (Optional)
# =============================================
print("\n📊 Generating summary plots...")

plt.figure(figsize=(12,5))
sns.countplot(data=df, x='standardized_type', order=df['standardized_type'].value_counts().index, palette='viridis')
plt.title('Violations by Standardized Type')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('violation_type_distribution.png')
print("💾 Saved: violation_type_distribution.png")

# Top 10 Police Stations Bar Chart (Using NEW Specific Priority)
plt.figure(figsize=(12,5))
top_stations = station_agg.head(10)
sns.barplot(data=top_stations, x='specific_priority', y='police_station', palette='rocket')
plt.title('Top 10 Police Stations by Specific Congestion Index')
plt.tight_layout()
plt.savefig('top_police_stations_specific.png')
print("💾 Saved: top_police_stations_specific.png")

# =============================================
# FINAL SUMMARY
# =============================================
print("\n" + "="*50)
print("🎉 ANALYSIS COMPLETE! 🎉")
print("="*50)
print(f"📊 Total usable records: {len(df):,}")
print(f"🏛️  Police stations analyzed: {df['police_station'].nunique()}")
print(f"📍 Hotspots map: bengaluru_parking_hotspots.html")
print(f"📋 Specific enforcement priority: specific_enforcement_priority.csv")
print("="*50)