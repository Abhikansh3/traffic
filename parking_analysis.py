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
df = pd.read_csv('jan to may police violation_anonymized791b166 (1).csv')  # CHANGE THIS TO YOUR FILE NAME
print(f"✅ Loaded {len(df)} rows with {len(df.columns)} columns.")

# --- AUTO-DETECT COLUMN NAMES (Makes it crash-proof) ---
print("\n🔍 Auto-detecting column names...")
col_mapping = {}

# Find Latitude
for col in df.columns:
    if 'lat' in col.lower():
        col_mapping['latitude'] = col
        break
# Find Longitude
for col in df.columns:
    if 'lon' in col.lower():
        col_mapping['longitude'] = col
        break
# Find Police Station
for col in df.columns:
    if 'police' in col.lower() or 'station' in col.lower():
        col_mapping['police_station'] = col
        break
# Find Junction
for col in df.columns:
    if 'junction' in col.lower():
        col_mapping['junction_name'] = col
        break
# Find Vehicle Number (could be vehicle_num, vehicle_no, vehicle number)
for col in df.columns:
    if 'vehicle' in col.lower() and ('num' in col.lower() or 'no' in col.lower() or 'number' in col.lower()):
        col_mapping['vehicle_num'] = col
        break
# Find Vehicle Type (could be vehicle_type, vehicle typ, vehicletype)
for col in df.columns:
    if 'vehicle' in col.lower() and ('type' in col.lower() or 'typ' in col.lower()):
        col_mapping['vehicle_type'] = col
        break
# Find Center Code
for col in df.columns:
    if 'center' in col.lower() or 'centre' in col.lower():
        col_mapping['center_code'] = col
        break
# Find Created Datetime
for col in df.columns:
    if 'created' in col.lower() and ('date' in col.lower() or 'time' in col.lower()):
        col_mapping['created_datetime'] = col
        break
# Find Validation Status
for col in df.columns:
    if 'validation' in col.lower() and 'status' in col.lower():
        col_mapping['validation_status'] = col
        break

print("✅ Detected columns:", col_mapping)

# Rename columns to standard names for the rest of the script
df = df.rename(columns={v: k for k, v in col_mapping.items() if v is not None})

# =============================================
# STEP 1.5: FILTER ONLY APPROVED RECORDS
# =============================================
if 'validation_status' in df.columns:
    print("\n✅ Filtering only 'approved' records...")
    df = df[df['validation_status'] == 'approved']
    print(f"✅ {len(df)} approved records remain.")
else:
    print("⚠️  'validation_status' column not found. Skipping approval filter.")

# =============================================
# STEP 2: CLEAN SPATIAL DATA (Lat/Lon)
# =============================================
print("\n🗺️  Cleaning spatial data...")

df['latitude'] = pd.to_numeric(df['latitude'], errors='coerce')
df['longitude'] = pd.to_numeric(df['longitude'], errors='coerce')
df = df.dropna(subset=['latitude', 'longitude'])
df = df[(df['latitude'] >= 12.5) & (df['latitude'] <= 13.5)]
df = df[(df['longitude'] >= 77.3) & (df['longitude'] <= 77.9)]
print(f"✅ After spatial cleaning: {len(df)} rows remain.")

# =============================================
# STEP 3: CLEAN VIOLATION_TYPE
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
        return 'OBSTRUCTIVE'
    if 'WRONG PARKING' in v:
        return 'WRONG_PARKING'
    if 'NO PARKING' in v:
        return 'NO_PARKING'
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

# Center Code (if exists)
if 'center_code' in df.columns:
    df['center_code'] = df['center_code'].fillna(0).astype(int)
    print(f"✅ Center codes found.")
else:
    df['center_code'] = 0
    print("⚠️  Center code column not found. Skipping.")

print(f"✅ {df['police_station'].nunique()} police stations, {df['is_junction'].sum()} junction-linked records.")

# =============================================
# STEP 5: FEATURE ENGINEERING (CRASH-PROOF)
# =============================================
print("\n⚖️  Calculating Base Severity...")

def get_severity(v):
    if v == 'OBSTRUCTIVE': return 10
    elif v == 'WRONG_PARKING': return 5
    elif v == 'NO_PARKING': return 2
    else: return 1

# --- VEHICLE SIZE MULTIPLIER (CRASH-PROOF) ---
def get_vehicle_weight(v):
    if pd.isna(v):
        return 1
    v = str(v).upper()
    if 'TANKER' in v or 'BUS' in v or 'TRUCK' in v:
        return 3
    elif 'MAXI' in v or 'CAR' in v:
        return 2
    elif 'SCOOTER' in v or 'BIKE' in v:
        return 1
    else:
        return 1

if 'vehicle_type' in df.columns:
    df['vehicle_weight'] = df['vehicle_type'].apply(get_vehicle_weight)
    print("✅ Vehicle type detected. Applying size multiplier.")
else:
    df['vehicle_weight'] = 1
    print("⚠️  Vehicle type column not found. Using default weight (1).")

df['severity_weight'] = df['standardized_type'].apply(get_severity) * df['vehicle_weight']
df['impact_score_base'] = df['severity_weight'] * (1 + (2 * df['is_junction']))

# --- REPEAT OFFENDER PENALTY (CRASH-PROOF) ---
if 'vehicle_num' in df.columns:
    print("\n🚗 Identifying repeat offenders...")
    vehicle_counts = df['vehicle_num'].value_counts().reset_index()
    vehicle_counts.columns = ['vehicle_num', 'repeat_count']
    df = df.merge(vehicle_counts, on='vehicle_num', how='left')
    df['repeat_penalty'] = df['repeat_count'].apply(lambda x: 1.5 if x > 5 else 1.0)
    print("✅ Repeat offender penalty applied.")
else:
    df['repeat_penalty'] = 1.0
    print("⚠️  Vehicle number column not found. Skipping repeat offender penalty.")

df['impact_score'] = df['impact_score_base'] * df['repeat_penalty']
print(f"✅ Final Impact Score range: {df['impact_score'].min()} to {df['impact_score'].max()}")

# =============================================
# STEP 5.5: PARSE DATETIME
# =============================================
print("\n📅 Calculating daily intensity...")
if 'created_datetime' in df.columns:
    df['created_datetime'] = pd.to_datetime(df['created_datetime'], errors='coerce')
    df = df.dropna(subset=['created_datetime'])
    print(f"✅ {len(df)} rows with valid datetime.")
else:
    print("⚠️  Datetime column not found. Using fallback (all violations count as 1 day).")
    df['created_datetime'] = pd.Timestamp.now()

# =============================================
# STEP 5.6: AI - SPATIAL CLUSTERING (DBSCAN)
# =============================================
print("\n🤖 Running AI Spatial Clustering (DBSCAN)...")

try:
    from sklearn.cluster import DBSCAN
    from sklearn.preprocessing import StandardScaler
    
    coords = df[['latitude', 'longitude']].copy()
    scaler = StandardScaler()
    coords_scaled = scaler.fit_transform(coords)
    
    db = DBSCAN(eps=0.3, min_samples=15, metric='euclidean')
    df['ai_cluster'] = db.fit_predict(coords_scaled)
    
    n_clusters = len(set(df['ai_cluster'])) - (1 if -1 in df['ai_cluster'] else 0)
    n_noise = list(df['ai_cluster']).count(-1)
    print(f"✅ AI identified {n_clusters} natural violation hotspots.")
    
    cluster_stats = df[df['ai_cluster'] != -1].groupby('ai_cluster').agg(
        violation_count=('latitude', 'count'),
        total_impact=('impact_score', 'sum'),
        avg_lat=('latitude', 'mean'),
        avg_lon=('longitude', 'mean'),
        top_junction=('junction_name', lambda x: x.mode()[0] if len(x.mode()) > 0 else 'Unknown')
    ).reset_index().sort_values('total_impact', ascending=False)
    
    print("\n🏅 TOP 5 AI-DETECTED HOTSPOTS:")
    print(cluster_stats[['ai_cluster', 'violation_count', 'total_impact', 'avg_lat', 'avg_lon']].head(5))
    cluster_stats.to_csv('ai_hotspots.csv', index=False)
except ImportError:
    print("⚠️  sklearn not installed. Skipping AI clustering.")
    df['ai_cluster'] = -1

# =============================================
# STEP 6: POLICE STATION RANKING (SCI)
# =============================================
print("\n📊 Calculating Specific Congestion Index (SCI)...")

station_agg = df.groupby('police_station').agg(
    total_violations=('impact_score', 'count'),
    total_impact=('impact_score', 'sum'),
    total_severity=('severity_weight', 'sum'),
    junction_count=('is_junction', 'sum'),
    unique_locations=('latitude', 'nunique'),
    active_days=('created_datetime', 'nunique')
).reset_index()

station_agg['active_days'] = station_agg['active_days'].replace(0, 1)
station_agg['unique_locations'] = station_agg['unique_locations'].replace(0, 1)

station_agg['daily_intensity'] = station_agg['total_violations'] / station_agg['active_days']
station_agg['avg_severity'] = station_agg['total_severity'] / station_agg['total_violations']
station_agg['junction_ratio'] = station_agg['junction_count'] / station_agg['total_violations']
station_agg['spatial_density'] = station_agg['total_violations'] / station_agg['unique_locations']

station_agg['specific_priority'] = (
    station_agg['daily_intensity'] * 
    station_agg['avg_severity'] * 
    (1 + station_agg['junction_ratio']) * 
    (1 + station_agg['spatial_density'] / 10)
)

station_agg = station_agg.sort_values('specific_priority', ascending=False)

print("\n🏆 TOP 10 POLICE STATIONS (SCI):")
print(station_agg[['police_station', 'total_violations', 'daily_intensity', 
                   'avg_severity', 'junction_ratio', 'specific_priority']].head(10))
station_agg.to_csv('specific_enforcement_priority.csv', index=False)

# =============================================
# STEP 6.1: CENTER CODE RANKING (If exists)
# =============================================
if df['center_code'].nunique() > 1:
    print("\n📍 Ranking by Center Code...")
    center_ranking = df.groupby('center_code').agg(
        total_violations=('impact_score', 'count'),
        total_impact=('impact_score', 'sum'),
        police_station=('police_station', 'first')
    ).reset_index().sort_values('total_impact', ascending=False)
    print(center_ranking.head(5))
    center_ranking.to_csv('center_code_ranking.csv', index=False)

# =============================================
# STEP 7: JUNCTION RANKING
# =============================================
junction_df = df[df['is_junction'] == 1]
if len(junction_df) > 0:
    junction_ranking = junction_df.groupby('junction_name').agg(
        total_violations=('impact_score', 'count'),
        total_impact=('impact_score', 'sum')
    ).reset_index().sort_values('total_impact', ascending=False)
    print("\n🚨 TOP 5 WORST JUNCTIONS:")
    print(junction_ranking.head(5))
    junction_ranking.to_csv('worst_junctions.csv', index=False)

# =============================================
# STEP 8: HEATMAP
# =============================================
print("\n🔥 Generating Heatmap...")
severe_df = df[df['severity_weight'] >= 5]
heat_data = severe_df[['latitude', 'longitude', 'impact_score']].dropna().values.tolist()

if len(heat_data) > 0:
    m = folium.Map(location=[12.9716, 77.5946], zoom_start=12)
    HeatMap(heat_data, radius=15, blur=10, gradient={0.4: 'blue', 0.65: 'lime', 0.8: 'yellow', 1: 'red'}).add_to(m)
    m.save('bengaluru_parking_hotspots.html')
    print("💾 Saved: bengaluru_parking_hotspots.html")

# =============================================
# FINAL SUMMARY
# =============================================
print("\n" + "="*50)
print("🎉 ANALYSIS COMPLETE! 🎉")
print("="*50)
print(f"📊 Total usable records: {len(df):,}")
print("="*50)