# Data Directory

This directory contains all data for the gold prospectivity prediction project.

## Directory Structure

```
data/
├── raw/              # Original, immutable data
├── processed/        # Cleaned and processed data
└── external/         # External reference data
```

## Required Data

To train the model effectively, you'll need the following types of data for Namibia:

### 1. Known Gold Deposits (CRITICAL)

**File:** `raw/gold_deposits.csv`

Required columns:
- `latitude` - Latitude in decimal degrees (WGS84)
- `longitude` - Longitude in decimal degrees (WGS84)
- `name` - Deposit name
- `type` - Type (Mine, Prospect, Occurrence)
- `status` - Operating status (optional)
- `tonnage` - Ore tonnage (optional)
- `grade` - Gold grade (optional)

**Sources:**
- Geological Survey of Namibia
- Ministry of Mines and Energy (MME)
- USGS Mineral Resources Data System
- MinDat.org
- Academic publications

### 2. Geochemical Data

**File:** `raw/geochemistry.csv`

Required columns:
- `sample_id` - Unique sample identifier
- `latitude` - Sample location latitude
- `longitude` - Sample location longitude
- `Au_ppb` - Gold concentration in parts per billion
- `As_ppm` - Arsenic (pathfinder element)
- `Cu_ppm` - Copper
- `Ag_ppm` - Silver
- `Pb_ppm` - Lead (optional)
- `Zn_ppm` - Zinc (optional)
- `sample_type` - Soil, stream sediment, rock

**Sources:**
- National geochemical surveys
- Geological Survey databases
- Exploration company reports
- Research institutions

### 3. Geological Data

**Format:** Shapefiles or GeoJSON

**Files:**
- `raw/geology.shp` - Geological units
- `raw/faults.shp` - Fault lines and structures
- `raw/lineaments.shp` - Lineaments from remote sensing
- `raw/contacts.shp` - Geological contacts

Required attributes:
- Lithology (rock type)
- Age (geological period)
- Formation name
- Fault type (for structural features)

**Sources:**
- Geological Survey of Namibia maps
- OneGeology portal
- Commission for the Geological Map of the World (CGMW)

### 4. Geophysical Data

**Format:** GeoTIFF rasters

**Files:**
- `raw/magnetics.tif` - Total magnetic intensity
- `raw/gravity.tif` - Bouguer gravity anomaly
- `raw/radiometrics_k.tif` - Potassium radiometrics
- `raw/radiometrics_th.tif` - Thorium radiometrics
- `raw/radiometrics_u.tif` - Uranium radiometrics

**Sources:**
- National geophysical surveys
- USGS crustal thickness data
- Satellite-derived data

### 5. Terrain Data

**Format:** GeoTIFF

**File:** `raw/dem.tif` - Digital Elevation Model

**Sources:**
- SRTM (Shuttle Radar Topography Mission)
- ASTER GDEM
- Google Earth Engine

## Data Sources

### Official Sources

1. **Geological Survey of Namibia**
   - Website: http://www.mme.gov.na/gsn/
   - Geological maps, reports, and data

2. **Ministry of Mines and Energy (Namibia)**
   - Mining licenses and exploration data
   - Production statistics

3. **USGS Mineral Resources Program**
   - Website: https://mrdata.usgs.gov/
   - International mineral resource data

### Research Data

4. **OneGeology**
   - Website: http://www.onegeology.org/
   - Global geological data portal

5. **Google Earth Engine**
   - Website: https://earthengine.google.com/
   - Satellite imagery and terrain data

6. **CGMW (Commission for the Geological Map of the World)**
   - Geological maps of Africa

### Commercial/Academic

7. **University Research Departments**
   - Contact geology departments in Namibia
   - Published research papers with supplementary data

8. **Mining Company Reports**
   - Technical reports (NI 43-101, JORC)
   - Available on company websites

## Sample Data Format

### gold_deposits.csv
```csv
name,latitude,longitude,type,status
Navachab,-22.4414,15.9372,Mine,Operating
Otjikoto,-20.0936,17.5937,Mine,Operating
Ondundu,-20.5,17.2,Prospect,Exploration
```

### geochemistry.csv
```csv
sample_id,latitude,longitude,Au_ppb,As_ppm,Cu_ppm,Ag_ppm,sample_type
S0001,-21.234,16.789,12.5,8.3,45.2,0.8,Soil
S0002,-21.236,16.791,8.2,5.1,32.1,0.5,Soil
S0003,-21.238,16.793,45.8,18.7,78.3,2.1,Stream_sediment
```

## Data Processing

Once you've collected the data:

1. Place raw data in `data/raw/`
2. Run the data processing scripts:
   ```python
   from src.data_processing import DataProcessor
   processor = DataProcessor()
   deposits = processor.load_deposit_data('data/raw/gold_deposits.csv')
   geochem = processor.load_geochemical_data('data/raw/geochemistry.csv')
   ```
3. Processed data will be saved to `data/processed/`

## Data Quality Checklist

Before running the model, ensure:

- ✅ Coordinate reference system is WGS84 (EPSG:4326)
- ✅ No missing coordinates
- ✅ Gold values are in consistent units (ppb)
- ✅ Geochemical values are positive
- ✅ Spatial coverage is adequate (at least 500 samples)
- ✅ Known deposits cover the study area
- ✅ Geological and geophysical data align spatially

## Notes

- This project includes synthetic data generation for testing
- Real data will significantly improve model accuracy
- Data licensing: Ensure you have rights to use collected data
- Privacy: Don't include proprietary exploration data without permission

## Contact

For data sharing or collaboration opportunities, please open an issue in the repository.
