# Gold Prospectivity Prediction in Namibia

A machine learning project for predicting gold deposit locations in Namibia using geological, geochemical, and geophysical data.

## Project Overview

This project uses **Mineral Prospectivity Mapping (MPM)** techniques to identify areas with high potential for gold deposits in Namibia. By combining various geospatial datasets with machine learning algorithms, we can predict where undiscovered gold deposits are most likely to be found.

## Methodology

### 1. Data Collection
The model requires the following types of data:

- **Geological Data:**
  - Lithology (rock types)
  - Structural features (faults, folds, lineaments)
  - Age of geological formations
  
- **Geochemical Data:**
  - Stream sediment samples
  - Soil geochemistry
  - Rock geochemistry
  - Anomaly concentrations (Au, As, Ag, Cu, etc.)

- **Geophysical Data:**
  - Magnetic data
  - Gravity data
  - Radiometric data

- **Known Deposits:**
  - Locations of existing gold mines
  - Historical gold occurrences
  - Exploration sites

### 2. Feature Engineering
- Calculate proximity to structural features (faults, lineaments)
- Derive terrain features (elevation, slope, aspect)
- Create spatial density maps
- Extract geochemical anomalies
- Generate buffer zones around known deposits

### 3. Machine Learning Models
We implement multiple algorithms for comparison:
- **Random Forest** - Handles non-linear relationships well
- **XGBoost** - High performance gradient boosting
- **LightGBM** - Fast and efficient for large datasets
- **Support Vector Machines** - Good for classification tasks

### 4. Evaluation
- ROC-AUC curves
- Precision-Recall curves
- Confusion matrices
- Spatial cross-validation (to avoid spatial autocorrelation)

## Project Structure

```
geosynth_predict/
├── data/
│   ├── raw/              # Original, immutable data
│   ├── processed/        # Cleaned and processed data
│   └── external/         # External reference data
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_feature_engineering.ipynb
│   └── 03_model_training.ipynb
├── src/
│   ├── data_processing.py
│   ├── feature_engineering.py
│   ├── model_training.py
│   └── prediction.py
├── models/               # Trained model files
├── outputs/
│   ├── maps/            # Generated prospectivity maps
│   ├── reports/         # Analysis reports
│   └── predictions/     # Prediction results
├── requirements.txt
└── README.md
```

## Installation

1. **Create a virtual environment:**
```bash
python -m venv venv
```

2. **Activate the environment:**
- Windows: `venv\Scripts\activate`
- Linux/Mac: `source venv/bin/activate`

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

## Data Sources

To build this model, you'll need to collect data from:

1. **Geological Survey of Namibia** - Geological maps and reports
2. **Ministry of Mines and Energy (Namibia)** - Mining data and exploration licenses
3. **USGS (United States Geological Survey)** - Global geochemical and geophysical data
4. **OneGeology** - International geological data portal
5. **CGMW (Commission for the Geological Map of the World)** - Geological maps
6. **Google Earth Engine** - Satellite imagery and terrain data
7. **Academic Publications** - Research papers on Namibian gold deposits

## Usage

### 1. Data Exploration
```bash
jupyter notebook notebooks/01_data_exploration.ipynb
```

### 2. Train the Model
```bash
python src/model_training.py
```

### 3. Generate Predictions
```bash
python src/prediction.py
```

## Key Features

- ✅ Geospatial data processing
- ✅ Multiple ML algorithms comparison
- ✅ Spatial cross-validation
- ✅ Interactive prospectivity maps
- ✅ Feature importance analysis
- ✅ Class imbalance handling (SMOTE)
- ✅ Model interpretation and visualization

## Expected Output

The model will generate:
1. **Prospectivity Maps** - Heat maps showing likelihood of gold deposits
2. **Feature Importance Rankings** - Which geological factors matter most
3. **Prediction Confidence Scores** - Reliability of predictions
4. **Target Areas** - High-priority locations for exploration

## Technical Considerations

### Handling Imbalanced Data
Gold deposits are rare, so we use:
- SMOTE (Synthetic Minority Over-sampling)
- Class weights adjustment
- Stratified sampling

### Spatial Autocorrelation
- Use spatial cross-validation instead of random splits
- Consider spatial clustering in validation strategy

### Model Interpretability
- SHAP values for feature importance
- Partial dependence plots
- Feature contribution analysis

## License

This project is for educational and research purposes.

## Contributing

Contributions are welcome! Please ensure all data used complies with licensing requirements.

## References

1. Carranza, E.J.M. (2008). "Geochemical Anomaly and Mineral Prospectivity Mapping in GIS"
2. Porwal, A. & Carranza, E.J.M. (2015). "Introduction to the Special Issue: GIS-based mineral potential modelling"
3. Geological Survey of Namibia publications on gold deposits

## Contact

For questions or collaboration opportunities, please open an issue in this repository.
