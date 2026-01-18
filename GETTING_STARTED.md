# Getting Started with Gold Prospectivity Prediction

This guide will help you set up and run the gold prospectivity prediction model for Namibia.

## Prerequisites

- Python 3.8 or higher
- pip (Python package installer)
- 4GB RAM minimum (8GB recommended)
- Internet connection (for initial setup)

## Quick Start (5 minutes)

### 1. Install Dependencies

Open a terminal/command prompt in the project directory and run:

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate

# On Linux/Mac:
source venv/bin/activate

# Install required packages
pip install -r requirements.txt
```

### 2. Run the Complete Pipeline

```bash
python main.py
```

This will:
- Generate synthetic data (for demonstration)
- Process and prepare data
- Engineer features
- Train multiple ML models
- Generate prospectivity maps
- Identify exploration targets

**Total runtime:** ~5-10 minutes (depending on your computer)

### 3. View Results

After running, check these outputs:

1. **Interactive Map** (open in browser):
   ```
   outputs/maps/interactive_prospectivity_map.html
   ```

2. **Prospectivity Map**:
   ```
   outputs/maps/prospectivity_map.png
   ```

3. **Exploration Targets**:
   ```
   outputs/predictions/exploration_targets.csv
   ```

4. **Model Performance**:
   ```
   outputs/reports/model_comparison.png
   ```

## Step-by-Step Workflow

### Option A: Use Jupyter Notebooks (Recommended for Exploration)

1. **Start Jupyter:**
   ```bash
   jupyter notebook
   ```

2. **Run notebooks in order:**
   - `notebooks/01_data_exploration.ipynb` - Explore and visualize data
   - `notebooks/02_feature_engineering.ipynb` - Create predictive features
   - `notebooks/03_model_training.ipynb` - Train and evaluate models

### Option B: Use Python Scripts

1. **Data Processing:**
   ```python
   from src.data_processing import DataProcessor
   
   processor = DataProcessor()
   deposits, geochem = processor.generate_synthetic_data()
   processor.save_processed_data(deposits, 'deposits.csv')
   ```

2. **Feature Engineering:**
   ```python
   from src.feature_engineering import FeatureEngineer
   
   engineer = FeatureEngineer()
   grid_gdf, features = engineer.create_all_features(grid, deposits, geochem, elements)
   ```

3. **Model Training:**
   ```python
   from src.model_training import GoldProspectivityModel
   
   trainer = GoldProspectivityModel()
   trainer.train_random_forest(X_train, y_train)
   trainer.evaluate_model(model, 'RandomForest', X_test, y_test)
   ```

4. **Prediction:**
   ```python
   from src.prediction import ProspectivityMapper
   
   mapper = ProspectivityMapper('models/RandomForest_model.pkl')
   scores = mapper.predict_prospectivity(grid_data, feature_names)
   mapper.create_prospectivity_map(grid_gdf, scores)
   ```

## Using Your Own Data

### 1. Prepare Your Data

Create these files in `data/raw/`:

- `gold_deposits.csv` - Known gold deposits
- `geochemistry.csv` - Geochemical sample data
- `geology.shp` - Geological map (optional)
- `faults.shp` - Structural features (optional)

See `data/README.md` for detailed format specifications.

### 2. Modify main.py

Replace the synthetic data generation:

```python
# Instead of:
deposits_df, geochem_df = processor.generate_synthetic_data()

# Use:
deposits_df = processor.load_deposit_data('data/raw/gold_deposits.csv')
geochem_df = processor.load_geochemical_data('data/raw/geochemistry.csv')
```

### 3. Run the Pipeline

```bash
python main.py
```

## Understanding the Output

### Prospectivity Scores

- **Range:** 0.0 to 1.0
- **0.0-0.2:** Very Low prospectivity
- **0.2-0.5:** Low prospectivity
- **0.5-0.75:** Moderate prospectivity
- **0.75-0.95:** High prospectivity
- **0.95-1.0:** Very High prospectivity

### Model Metrics

- **ROC-AUC:** Area Under ROC Curve (higher is better, >0.8 is good)
- **F1 Score:** Balance of precision and recall (>0.7 is good)
- **Accuracy:** Overall correctness (can be misleading with imbalanced data)

### Exploration Targets

The model identifies high-priority areas based on:
- Highest prospectivity scores
- Geological favorability
- Geochemical anomalies
- Proximity to structural features

## Troubleshooting

### Issue: Import errors

**Solution:** Make sure you activated the virtual environment:
```bash
# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

### Issue: Out of memory

**Solution:** Reduce grid resolution in `main.py`:
```python
grid_gdf = processor.create_training_grid(bounds, resolution=0.1)  # Increase from 0.05
```

### Issue: Low model performance

**Possible causes:**
- Insufficient training data
- Poor quality data
- Imbalanced classes
- Missing important features

**Solutions:**
- Collect more deposit locations
- Add geological/geophysical data
- Adjust SMOTE parameters
- Engineer additional features

### Issue: Slow execution

**Solutions:**
- Reduce number of trees in models (n_estimators=50 instead of 200)
- Reduce grid resolution
- Use fewer geochemical samples
- Enable parallel processing (already set with n_jobs=-1)

## Customization

### Change Study Area

Edit bounds in `main.py`:
```python
bounds = (min_lon, min_lat, max_lon, max_lat)
```

### Adjust Model Parameters

In `main.py`, modify training calls:
```python
trainer.train_random_forest(
    X_train, y_train,
    n_estimators=300,      # More trees
    max_depth=25,          # Deeper trees
    min_samples_split=10   # More conservative splits
)
```

### Add New Features

In `src/feature_engineering.py`, add methods:
```python
def calculate_my_feature(self, grid, data):
    # Your custom feature calculation
    return grid
```

### Change Target Element

To predict copper instead of gold:
1. Use Cu_ppm instead of Au_ppb in geochemical data
2. Update buffer distances (copper deposits may have different spatial patterns)
3. Retrain models

## Advanced Usage

### Cross-Validation

```python
from sklearn.model_selection import cross_val_score

scores = cross_val_score(model, X, y, cv=5, scoring='roc_auc')
print(f"Cross-validation scores: {scores.mean():.3f} (+/- {scores.std():.3f})")
```

### Hyperparameter Tuning

```python
from sklearn.model_selection import GridSearchCV

param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [10, 20, 30],
    'min_samples_split': [2, 5, 10]
}

grid_search = GridSearchCV(RandomForestClassifier(), param_grid, cv=5)
grid_search.fit(X_train, y_train)
```

### Feature Selection

```python
from sklearn.feature_selection import SelectKBest, f_classif

selector = SelectKBest(f_classif, k=20)
X_selected = selector.fit_transform(X, y)
selected_features = [feature_names[i] for i in selector.get_support(indices=True)]
```

## Best Practices

1. **Start with synthetic data** to understand the workflow
2. **Gradually add real data** as you collect it
3. **Validate predictions** with field work when possible
4. **Keep track of model versions** and performance
5. **Document data sources** and preprocessing steps
6. **Respect data licensing** and privacy requirements
7. **Collaborate with geologists** for domain expertise

## Resources

### Learning Materials

- **Mineral Prospectivity Mapping:**
  - Carranza, E.J.M. (2008). "Geochemical Anomaly and Mineral Prospectivity Mapping in GIS"
  
- **Machine Learning for Geology:**
  - Hastie et al. "The Elements of Statistical Learning"
  - Applied ML courses on Coursera, edX

- **Geospatial Python:**
  - GeoPandas documentation: https://geopandas.org/
  - Rasterio documentation: https://rasterio.readthedocs.io/

### Community

- GIS Stack Exchange: https://gis.stackexchange.com/
- r/geologycareers on Reddit
- LinkedIn groups for mineral exploration

## Next Steps

1. ✅ Run the demo with synthetic data
2. ✅ Explore the generated maps and reports
3. 🔄 Collect real geological data for Namibia
4. 🔄 Retrain models with real data
5. 🔄 Validate high-priority targets
6. 🔄 Conduct field verification
7. 🔄 Refine model based on results

## Support

If you encounter issues:
1. Check this guide first
2. Review the error messages carefully
3. Check `data/README.md` for data format requirements
4. Open an issue on GitHub with:
   - Error message
   - Steps to reproduce
   - Your environment (OS, Python version)

Good luck with your exploration! 🌟💎
