#!/usr/bin/env python3
"""
Convert copper.geojson to CSV format for the prospectivity model
"""

import json
import csv

# Read the GeoJSON file
with open('data/raw/copper.geojson', 'r') as f:
    data = json.load(f)

# Extract features
features = data['features']

# Prepare CSV data
csv_data = []
for feature in features:
    props = feature['properties']
    geom = feature['geometry']

    # Extract coordinates (assuming Point geometry)
    if geom['type'] == 'MultiPoint':
        # Take the first point if MultiPoint
        lon, lat = geom['coordinates'][0]
    else:
        lon, lat = geom['coordinates']

    # Create row
    row = {
        'name': props.get('name', 'Unknown'),
        'latitude': lat,
        'longitude': lon,
        'type': props.get('type', 'deposit'),
        'status': 'Unknown',
        'tonnage': None,
        'grade': None
    }
    csv_data.append(row)

# Write to CSV
with open('data/raw/copper_deposits.csv', 'w', newline='') as f:
    fieldnames = ['name', 'latitude', 'longitude', 'type', 'status', 'tonnage', 'grade']
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(csv_data)

print(f"Successfully converted {len(csv_data)} copper deposits to CSV format")
print("Saved to: data/raw/copper_deposits.csv")