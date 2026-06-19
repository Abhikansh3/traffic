import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import ast
from datetime import datetime

# ==========================================
# 1. LOAD THE DATA
# ==========================================
# Replace 'your_file.csv' with the actual file path
df = pd.read_csv('jan to may police violation_anonymized791b166 (1).csv')

print(f"Total rows loaded: {len(df)}")
print(df.head())
print(df.columns)

# ==========================================
# 2. CLEAN THE DATETIME COLUMN
# ==========================================
# The 'created_datetime' has mixed formats (e.g., '2023-11-20 00:2' and '2023-11-24 22:4')
# We use pandas' flexible parser with errors='coerce' to handle bad formats.
df['created_datetime'] = pd.to_datetime(df['created_datetime'], errors='coerce')

# Drop rows where datetime could not be parsed (they become NaT)
df = df.dropna(subset=['created_datetime'])
print(f"Rows after cleaning datetime: {len(df)}")

# Extract useful time features
df['hour'] = df['created_datetime'].dt.hour
df['day_of_week'] = df['created_datetime'].dt.dayofweek  # 0=Monday, 6=Sunday
df['day_name'] = df['created_datetime'].dt.day_name()
df['month'] = df['created_datetime'].dt.month

# ==========================================
# 3. CLEAN THE VIOLATION_TYPE COLUMN
# ==========================================
# The column contains strings like '["WRONG PARKING", "PARKING NEAR ROAD CROSSING"]'
# We convert it to a real Python list safely.

def parse_violation_list(value):
    if pd.isna(value):
        return []
    try:
        # ast.literal_eval safely converts the string to a list
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return []

df['violation_list'] = df['violation_type'].apply(parse_violation_list)

# Create a new column with the FIRST violation type (for simple counting)
# If the list is empty, assign 'UNKNOWN'
df['primary_violation'] = df['violation_list'].apply(
    lambda x: x[0] if len(x) > 0 else 'UNKNOWN'
)

# Standardize categories (optional, but good for grouping)
def standardize(v):
    if v == 'UNKNOWN':
        return 'UNKNOWN'
    if 'ROAD CROSSING' in v or 'MAIN ROAD' in v:
        return 'OBSTRUCTIVE_PARKING'
    if 'WRONG PARKING' in v:
        return 'WRONG_PARKING'
    if 'NO PARKING' in v:
        return 'NO_PARKING'
    return v

df['standardized_violation'] = df['primary_violation'].apply(standardize)

# ==========================================
# 4. GENERATE THE HISTOGRAMS / PLOTS
# ==========================================

# Set a nice style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)

# --- Plot 1: Violations by Hour of Day ---
plt.figure()
sns.histplot(df['hour'], bins=24, kde=False, color='skyblue', edgecolor='black')
plt.title('Distribution of Parking Violations by Hour of Day', fontsize=16)
plt.xlabel('Hour of Day (0 = midnight)')
plt.ylabel('Number of Violations')
plt.xticks(range(0, 24))
plt.tight_layout()
plt.savefig('violations_by_hour.png')  # saves to current folder
plt.show()

# --- Plot 2: Violations by Day of Week ---
plt.figure()
order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
sns.countplot(data=df, x='day_name', order=order, palette='viridis')
plt.title('Parking Violations by Day of Week', fontsize=16)
plt.xlabel('Day')
plt.ylabel('Number of Violations')
plt.tight_layout()
plt.savefig('violations_by_day.png')
plt.show()

# --- Plot 3: Top 10 Police Stations with Most Violations ---
plt.figure()
top_stations = df['police_station'].value_counts().head(10)
sns.barplot(x=top_stations.values, y=top_stations.index, palette='rocket')
plt.title('Top 10 Police Stations by Violation Count', fontsize=16)
plt.xlabel('Number of Violations')
plt.ylabel('Police Station')
plt.tight_layout()
plt.savefig('top_police_stations.png')
plt.show()

# --- Plot 4: Violations by Standardized Type ---
plt.figure()
sns.countplot(data=df, x='standardized_violation', order=df['standardized_violation'].value_counts().index, palette='muted')
plt.title('Violations by Standardized Type', fontsize=16)
plt.xlabel('Violation Category')
plt.ylabel('Count')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('violations_by_type.png')
plt.show()

# --- Plot 5: Heatmap of Hour vs. Day of Week (Optional but powerful) ---
# This shows when hotspots occur (e.g., Friday evenings)
plt.figure(figsize=(14, 8))
# Create a pivot table: rows = day, columns = hour
pivot = df.groupby(['day_name', 'hour']).size().unstack(fill_value=0)
# Reorder days
pivot = pivot.reindex(['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'])
sns.heatmap(pivot, cmap='Reds', annot=False, cbar_kws={'label': 'Number of Violations'})
plt.title('Violation Heatmap: Hour vs. Day of Week', fontsize=16)
plt.xlabel('Hour of Day')
plt.ylabel('Day of Week')
plt.tight_layout()
plt.savefig('hour_vs_day_heatmap.png')
plt.show()

# ==========================================
# 5. PRINT SUMMARY STATISTICS
# ==========================================
print("\n--- SUMMARY STATISTICS ---")
print(f"Date range: {df['created_datetime'].min()} to {df['created_datetime'].max()}")
print(f"Peak violation hour: {df['hour'].mode()[0]}")
print(f"Day with most violations: {df['day_name'].mode()[0]}")
print(f"Most common violation type: {df['standardized_violation'].mode()[0]}")
print(f"Police station with most violations: {df['police_station'].value_counts().index[0]} ({df['police_station'].value_counts().values[0]} violations)")