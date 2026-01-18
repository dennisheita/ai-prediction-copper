# Gold Prospectivity Prediction - ML Architecture

## Overview

This system uses **Supervised Machine Learning** for **Binary Classification** to predict gold prospectivity. The architecture combines geospatial data processing with ensemble machine learning methods.

---

## 1. Problem Formulation

### Type: Binary Classification
- **Positive Class (1)**: Areas likely to contain gold deposits
- **Negative Class (0)**: Barren areas (no gold)

### Input: Spatial Features
- Geological characteristics
- Geochemical values
- Proximity to known deposits
- Terrain features
- Structural geology

### Output: Prospectivity Score
- Probability between 0 and 1
- Higher values = Higher likelihood of gold

---

## 2. Complete Architecture Pipeline

```
┌─────────────────────────────────────────────────────────────────┐
│                     DATA COLLECTION LAYER                        │
├─────────────────────────────────────────────────────────────────┤
│  • Known Gold Deposits (GeoJSON/Shapefile)                      │
│  • Geochemical Samples (CSV)                                     │
│  • Geological Maps (Shapefiles)                                  │
│  • Geophysical Data (Rasters)                                    │
│  • Digital Elevation Model (GeoTIFF)                             │
└─────────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────────┐
│                  DATA PREPROCESSING LAYER                        │
├─────────────────────────────────────────────────────────────────┤
│  1. Coordinate System Normalization (WGS84 → UTM)               │
│  2. Missing Value Handling                                       │
│  3. Outlier Detection & Treatment                                │
│  4. Spatial Grid Generation (Regular sampling grid)             │
│  5. Label Creation (Buffer zones around deposits)               │
└─────────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────────┐
│                  FEATURE ENGINEERING LAYER                       │
├─────────────────────────────────────────────────────────────────┤
│  SPATIAL FEATURES:                                               │
│    • Distance to nearest known deposit                           │
│    • Distance to faults/lineaments                               │
│    • Distance to geological contacts                             │
│    • Spatial density of deposits (kernel density)               │
│                                                                  │
│  GEOCHEMICAL FEATURES:                                           │
│    • Au, As, Cu, Ag concentrations (interpolated)              │
│    • Log-transformed values                                      │
│    • Geochemical anomaly scores (z-scores)                      │
│    • Element ratios (Au/Ag, Cu/Zn)                              │
│                                                                  │
│  TERRAIN FEATURES:                                               │
│    • Elevation                                                   │
│    • Slope                                                       │
│    • Aspect                                                      │
│    • Topographic wetness index                                  │
│                                                                  │
│  INTERACTION FEATURES:                                           │
│    • Feature1 × Feature2 (non-linear relationships)            │
│                                                                  │
│  Total: ~20-30 features per grid point                          │
└─────────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────────┐
│               CLASS IMBALANCE HANDLING LAYER                     │
├─────────────────────────────────────────────────────────────────┤
│  Problem: Gold deposits are rare (1-5% of data)                 │
│  Solution: SMOTE (Synthetic Minority Over-sampling Technique)   │
│                                                                  │
│  Process:                                                        │
│    1. Find k-nearest neighbors of minority samples              │
│    2. Generate synthetic samples along lines between neighbors  │
│    3. Balance class distribution to ~50:50 or 40:60            │
│                                                                  │
│  Alternative: Weighted loss functions                            │
└─────────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────────┐
│                   MACHINE LEARNING MODELS                        │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  MODEL 1: RANDOM FOREST CLASSIFIER                        │  │
│  ├──────────────────────────────────────────────────────────┤  │
│  │  Architecture:                                            │  │
│  │    • Ensemble of 100-200 Decision Trees                   │  │
│  │    • Each tree: max_depth=20, min_samples_split=5        │  │
│  │    • Bootstrap sampling with replacement                  │  │
│  │    • Feature bagging (random feature subset per split)   │  │
│  │                                                           │  │
│  │  How it works:                                           │  │
│  │    1. Train multiple trees on random subsets             │  │
│  │    2. Each tree makes independent prediction             │  │
│  │    3. Final prediction = Average of all trees            │  │
│  │                                                           │  │
│  │  Strengths:                                              │  │
│  │    ✓ Handles non-linear relationships                    │  │
│  │    ✓ Feature importance ranking                          │  │
│  │    ✓ Robust to outliers                                  │  │
│  │    ✓ No feature scaling needed                           │  │
│  └──────────────────────────────────────────────────────────┘  │
│                                                                  │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  MODEL 2: XGBOOST (Extreme Gradient Boosting)            │  │
│  ├──────────────────────────────────────────────────────────┤  │
│  │  Architecture:                                            │  │
│  │    • Sequential ensemble of weak learners (trees)         │  │
│  │    • Each tree corrects errors of previous trees          │  │
│  │    • Parameters: n_estimators=200, max_depth=6,          │  │
│  │                  learning_rate=0.1                        │  │
│  │                                                           │  │
│  │  Training Process:                                        │  │
│  │    1. Initialize with base prediction                     │  │
│  │    2. Calculate residuals (errors)                        │  │
│  │    3. Fit new tree to predict residuals                   │  │
│  │    4. Add tree to ensemble with learning_rate weight     │  │
│  │    5. Repeat for n_estimators iterations                  │  │
│  │                                                           │  │
│  │  Loss Function:                                           │  │
│  │    Binary Cross-Entropy + L1/L2 Regularization           │  │
│  │    Loss = -[y*log(p) + (1-y)*log(1-p)] + λ||w||         │  │
│  │                                                           │  │
│  │  Strengths:                                              │  │
│  │    ✓ State-of-the-art performance                        │  │
│  │    ✓ Handles missing data                                │  │
│  │    ✓ Built-in regularization                             │  │
│  │    ✓ Parallel tree construction                          │  │
│  └──────────────────────────────────────────────────────────┘  │
│                                                                  │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  MODEL 3: LIGHTGBM (Light Gradient Boosting Machine)     │  │
│  ├──────────────────────────────────────────────────────────┤  │
│  │  Architecture:                                            │  │
│  │    • Gradient boosting with leaf-wise tree growth         │  │
│  │    • Histogram-based splitting                            │  │
│  │    • Parameters: n_estimators=200, max_depth=6           │  │
│  │                                                           │  │
│  │  Key Innovations:                                         │  │
│  │    • GOSS (Gradient-based One-Side Sampling)             │  │
│  │    • EFB (Exclusive Feature Bundling)                    │  │
│  │    • Faster training than XGBoost                        │  │
│  │                                                           │  │
│  │  Strengths:                                              │  │
│  │    ✓ Very fast training                                  │  │
│  │    ✓ Low memory usage                                    │  │
│  │    ✓ High accuracy                                       │  │
│  │    ✓ Handles large datasets well                        │  │
│  └──────────────────────────────────────────────────────────┘  │
│                                                                  │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │  MODEL 4: SUPPORT VECTOR MACHINE (SVM)                   │  │
│  ├──────────────────────────────────────────────────────────┤  │
│  │  Architecture:                                            │  │
│  │    • Kernel-based classifier (RBF kernel)                 │  │
│  │    • Finds optimal hyperplane in high-dimensional space  │  │
│  │                                                           │  │
│  │  Kernel Function (RBF):                                   │  │
│  │    K(x,x') = exp(-γ||x-x'||²)                            │  │
│  │                                                           │  │
│  │  Objective:                                               │  │
│  │    Maximize margin between classes                        │  │
│  │    min (1/2)||w||² + C∑ξᵢ                                │  │
│  │                                                           │  │
│  │  Strengths:                                              │  │
│  │    ✓ Effective in high dimensions                        │  │
│  │    ✓ Memory efficient                                    │  │
│  │    ✓ Versatile (different kernels)                       │  │
│  └──────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────────┐
│                    MODEL EVALUATION LAYER                        │
├─────────────────────────────────────────────────────────────────┤
│  Metrics:                                                        │
│    • ROC-AUC: Area under ROC curve (0-1, higher better)         │
│    • F1 Score: Harmonic mean of precision & recall              │
│    • Precision: TP / (TP + FP)                                   │
│    • Recall: TP / (TP + FN)                                      │
│    • Confusion Matrix                                            │
│                                                                  │
│  Validation Strategy:                                            │
│    • Train/Test Split: 75%/25% (stratified)                     │
│    • 5-Fold Cross-Validation                                     │
│    • Spatial Cross-Validation (avoid spatial autocorrelation)   │
└─────────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────────┐
│                    MODEL SELECTION LAYER                         │
├─────────────────────────────────────────────────────────────────┤
│  Selection Criteria:                                             │
│    1. Highest ROC-AUC score                                      │
│    2. Good F1 score (balanced precision/recall)                 │
│    3. Generalization ability (cross-validation)                 │
│                                                                  │
│  Best Model → Save for production                                │
└─────────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────────┐
│                    PREDICTION LAYER                              │
├─────────────────────────────────────────────────────────────────┤
│  Input: Grid of study area with features                        │
│  Process: model.predict_proba(X)                                 │
│  Output: Prospectivity score for each grid cell                 │
│                                                                  │
│  Classification:                                                 │
│    Very High:  P ≥ 0.95 (Top 5%)                                │
│    High:       0.75 ≤ P < 0.95                                  │
│    Moderate:   0.50 ≤ P < 0.75                                  │
│    Low:        0.25 ≤ P < 0.50                                  │
│    Very Low:   P < 0.25                                          │
└─────────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────────┐
│                  VISUALIZATION LAYER                             │
├─────────────────────────────────────────────────────────────────┤
│  • Static Maps: matplotlib/seaborn                               │
│  • Interactive Maps: Folium (Leaflet.js)                        │
│  • Heat Maps: Prospectivity overlays                            │
│  • Target Identification: Top N high-priority areas             │
└─────────────────────────────────────────────────────────────────┘
```

---

## 3. Detailed Training Methodology

### 3.1 Supervised Learning Approach

**Training Data Creation:**
```python
# Positive samples: Buffer around known deposits
buffer_zone = 2000m around each deposit
label[inside_buffer] = 1  # Gold present

# Negative samples: Rest of study area
label[outside_buffer] = 0  # No gold
```

**Feature Matrix:**
```
X = [
    [dist_to_deposit, Au_ppb, elevation, slope, ...],  # Sample 1
    [dist_to_deposit, Au_ppb, elevation, slope, ...],  # Sample 2
    ...
]
y = [1, 0, 1, 0, ...]  # Labels
```

### 3.2 Training Process

**Step 1: Data Split**
```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    test_size=0.25,
    stratify=y,  # Maintain class distribution
    random_state=42
)
```

**Step 2: Handle Imbalance (SMOTE)**
```python
# Original: 5% positive, 95% negative
# After SMOTE: 50% positive, 50% negative

smote = SMOTE(sampling_strategy='auto', k_neighbors=5)
X_balanced, y_balanced = smote.fit_resample(X_train, y_train)
```

**Step 3: Model Training**

**Random Forest:**
```python
model = RandomForestClassifier(
    n_estimators=200,      # 200 trees
    max_depth=20,          # Max tree depth
    min_samples_split=5,   # Min samples to split node
    min_samples_leaf=2,    # Min samples in leaf
    class_weight='balanced',  # Handle remaining imbalance
    bootstrap=True,        # Bootstrap sampling
    max_features='sqrt',   # Random feature subset
    n_jobs=-1             # Parallel processing
)

model.fit(X_balanced, y_balanced)
```

**XGBoost:**
```python
# Training loop (simplified):
predictions = base_value  # Initialize

for iteration in range(n_estimators):
    # Calculate gradients
    residuals = y_true - predictions
    
    # Fit tree to gradients
    tree = DecisionTree(max_depth=6)
    tree.fit(X, residuals)
    
    # Update predictions
    predictions += learning_rate * tree.predict(X)
    
    # Apply regularization
    loss += lambda * tree.complexity()
```

**Step 4: Prediction**
```python
# Get probability scores
y_prob = model.predict_proba(X_test)[:, 1]

# Binary prediction (threshold = 0.5)
y_pred = (y_prob >= 0.5).astype(int)
```

---

## 4. Mathematical Foundations

### 4.1 Loss Functions

**Binary Cross-Entropy (Log Loss):**
```
L(y, ŷ) = -[y·log(ŷ) + (1-y)·log(1-ŷ)]

Where:
  y = true label (0 or 1)
  ŷ = predicted probability
```

**Gradient Boosting Objective:**
```
Obj = Σ L(yᵢ, ŷᵢ) + Σ Ω(fₖ)
      i=1              k=1

Where:
  First term: Training loss
  Second term: Regularization (prevents overfitting)
  
Ω(f) = γT + (λ/2)||w||²
  T = number of leaves
  w = leaf weights
```

### 4.2 Feature Importance

**Gini Importance (Random Forest):**
```
Importance(feature) = Σ (weighted_impurity_decrease)
                       all nodes using feature

Gini Impurity = 1 - Σ pᵢ²
                    i=1
Where pᵢ = proportion of class i
```

**Gain Importance (XGBoost/LightGBM):**
```
Importance(feature) = Σ gain from splits using feature
```

---

## 5. Why This Architecture?

### 5.1 Ensemble Methods

**Advantages:**
- ✅ **Capture Complex Patterns**: Non-linear relationships in geology
- ✅ **Robust**: Multiple models reduce overfitting
- ✅ **Feature Interactions**: Automatically detect complex interactions
- ✅ **Handle Mixed Data**: Numerical, categorical, spatial features

### 5.2 Comparison with Other Approaches

| Approach | Pros | Cons | Suitability |
|----------|------|------|-------------|
| **Neural Networks** | Deep patterns | Need large data | ❌ Limited training data |
| **Logistic Regression** | Interpretable | Linear only | ❌ Complex geology |
| **Ensemble Trees** | Non-linear, robust | Less interpretable | ✅ Perfect for this |
| **SVM** | High-dimensional | Slow on large data | ⚠️ Good as comparison |

### 5.3 Domain-Specific Advantages

**For Mineral Prospectivity:**
1. **Spatial Heterogeneity**: Geology varies dramatically - trees handle this well
2. **Feature Importance**: Geologists need to know which factors matter
3. **Limited Training Data**: Ensemble methods work with small datasets
4. **Mixed Feature Types**: Distance, concentration, categorical geology
5. **Imbalanced Classes**: Deposits are rare - SMOTE helps

---

## 6. Hyperparameter Tuning

### Grid Search Example:
```python
param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [10, 20, 30],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

grid_search = GridSearchCV(
    RandomForestClassifier(),
    param_grid,
    cv=5,
    scoring='roc_auc',
    n_jobs=-1
)

grid_search.fit(X_train, y_train)
best_model = grid_search.best_estimator_
```

---

## 7. Inference Pipeline

```python
# 1. Load trained model
model = joblib.load('best_model.pkl')

# 2. Prepare new data
new_area = create_grid(bounds, resolution=0.05)
features = engineer_features(new_area, geochem_data)

# 3. Predict
prospectivity = model.predict_proba(features)[:, 1]

# 4. Classify
targets = new_area[prospectivity > 0.8]  # High prospectivity

# 5. Visualize
create_map(new_area, prospectivity, targets)
```

---

## 8. Performance Metrics Explained

### ROC-AUC (Receiver Operating Characteristic - Area Under Curve)

```
TPR (True Positive Rate) = TP / (TP + FN)  [Sensitivity]
FPR (False Positive Rate) = FP / (FP + TN)

AUC = ∫ TPR(FPR) d(FPR)

Interpretation:
  0.5 = Random guessing
  0.7-0.8 = Good
  0.8-0.9 = Excellent
  0.9-1.0 = Outstanding
```

### F1 Score

```
Precision = TP / (TP + FP)  [How many predictions are correct]
Recall = TP / (TP + FN)     [How many actual deposits found]

F1 = 2 × (Precision × Recall) / (Precision + Recall)

Balances precision and recall
```

---

## 9. Production Deployment

```python
class GoldProspectivityAPI:
    """Production-ready prediction service"""
    
    def __init__(self, model_path):
        self.model = joblib.load(model_path)
        self.feature_engineer = FeatureEngineer()
    
    def predict_area(self, latitude, longitude, radius_km):
        """Predict prospectivity for area around point"""
        
        # 1. Create grid
        grid = self.create_grid_around_point(
            latitude, longitude, radius_km
        )
        
        # 2. Engineer features
        features = self.feature_engineer.transform(grid)
        
        # 3. Predict
        scores = self.model.predict_proba(features)[:, 1]
        
        # 4. Return results
        return {
            'prospectivity_scores': scores,
            'high_priority_targets': self.identify_targets(grid, scores),
            'confidence_map': self.create_map(grid, scores)
        }
```

---

## 10. Future Enhancements

### Potential Improvements:
1. **Deep Learning**: CNN for spatial patterns
2. **Transfer Learning**: Pre-train on global mineral data
3. **Multi-Task Learning**: Predict multiple commodities
4. **Attention Mechanisms**: Focus on important spatial regions
5. **Bayesian Optimization**: Better hyperparameter tuning
6. **Ensemble of Ensembles**: Stack multiple models

---

## Summary

**Architecture Type**: Ensemble Machine Learning (Supervised Learning)

**Key Components**:
- 4 ML models (Random Forest, XGBoost, LightGBM, SVM)
- SMOTE for class imbalance
- 20-30 engineered features
- Spatial cross-validation
- Probability-based prediction

**Why It Works**:
- Captures complex geological patterns
- Handles limited training data
- Provides feature importance
- Robust to noise and outliers
- Production-ready

This architecture is specifically designed for **mineral prospectivity mapping** and represents current best practices in the field.
