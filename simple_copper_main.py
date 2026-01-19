"""
Simplified Copper Prospectivity Prediction

This script runs a simplified pipeline using only basic packages:
1. Load and process copper deposit data
2. Create basic features from geological data
3. Train models
4. Generate predictions
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import roc_auc_score, f1_score, classification_report
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')


def load_copper_deposits(filepath):
    """Load copper deposit data."""
    print(f"Loading copper deposits from {filepath}...")
    df = pd.read_csv(filepath)
    print(f"Loaded {len(df)} copper deposits")
    return df


def create_simplified_features(grid_df, deposits_df):
    """
    Create simplified features from basic data.
    """
    print("Creating simplified features...")

    features = []

    # Basic coordinate features
    features.extend(['latitude', 'longitude'])

    # Distance to nearest deposit (simplified)
    grid_coords = grid_df[['latitude', 'longitude']].values
    deposit_coords = deposits_df[['latitude', 'longitude']].values

    distances = []
    for grid_point in grid_coords:
        # Calculate distance to nearest deposit (simplified Euclidean)
        min_dist = min(np.sqrt((grid_point[0] - dep[0])**2 + (grid_point[1] - dep[1])**2)
                      for dep in deposit_coords)
        distances.append(min_dist)

    grid_df['dist_to_deposit'] = distances
    features.append('dist_to_deposit')

    # Deposit density (simplified)
    densities = []
    radius = 0.2  # degrees
    for grid_point in grid_coords:
        count = sum(1 for dep in deposit_coords
                   if np.sqrt((grid_point[0] - dep[0])**2 + (grid_point[1] - dep[1])**2) <= radius)
        density = count / (np.pi * radius**2)
        densities.append(density)

    grid_df['deposit_density'] = densities
    features.append('deposit_density')

    print(f"Created {len(features)} features: {features}")
    return grid_df, features


def label_training_data(grid_df, deposits_df, buffer_distance=0.05):
    """Label grid points as copper present/absent."""
    print("Labeling training data...")

    grid_coords = grid_df[['latitude', 'longitude']].values
    deposit_coords = deposits_df[['latitude', 'longitude']].values

    labels = []
    for grid_point in grid_coords:
        # Check if within buffer of any deposit
        is_near_deposit = any(
            np.sqrt((grid_point[0] - dep[0])**2 + (grid_point[1] - dep[1])**2) <= buffer_distance
            for dep in deposit_coords
        )
        labels.append(1 if is_near_deposit else 0)

    grid_df['copper_present'] = labels

    n_positive = sum(labels)
    n_negative = len(labels) - n_positive
    print(f"Labeled data: {n_positive} positive, {n_negative} negative samples")
    print(f"Class imbalance ratio: 1:{n_negative/n_positive:.1f}")

    return grid_df


def main():
    """
    Simplified copper prospectivity modeling pipeline.
    """

    print("="*60)
    print("SIMPLIFIED COPPER PROSPECTIVITY PREDICTION")
    print("="*60)

    # Load copper deposits
    deposits_df = load_copper_deposits('data/raw/copper_deposits.csv')

    # Create training grid (simplified)
    bounds = (
        deposits_df.longitude.min() - 0.5,
        deposits_df.latitude.min() - 0.5,
        deposits_df.longitude.max() + 0.5,
        deposits_df.latitude.max() + 0.5
    )

    print(f"Creating grid with bounds: {bounds}")

    # Create grid points (smaller grid for faster processing)
    lat_range = np.arange(bounds[1], bounds[3], 0.05)
    lon_range = np.arange(bounds[0], bounds[2], 0.05)

    grid_points = []
    for lat in lat_range:
        for lon in lon_range:
            grid_points.append({'latitude': lat, 'longitude': lon})

    grid_df = pd.DataFrame(grid_points)
    print(f"Created grid with {len(grid_df)} points")

    # Label training data
    grid_df = label_training_data(grid_df, deposits_df, buffer_distance=0.1)

    # Create features
    grid_df, feature_names = create_simplified_features(grid_df, deposits_df)

    # Prepare data for training
    X = grid_df[feature_names]
    y = grid_df['copper_present']

    print(f"\nTraining data shape: {X.shape}")
    print(f"Feature names: {feature_names}")
    print(f"Target distribution: {y.value_counts().to_dict()}")

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    print(f"Train set: {len(X_train)} samples")
    print(f"Test set: {len(X_test)} samples")

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train Random Forest
    print("\n" + "="*60)
    print("TRAINING RANDOM FOREST MODEL")
    print("="*60)

    rf_model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight='balanced'
    )

    rf_model.fit(X_train_scaled, y_train)

    # Evaluate
    y_pred = rf_model.predict(X_test_scaled)
    y_pred_proba = rf_model.predict_proba(X_test_scaled)[:, 1]

    roc_auc = roc_auc_score(y_test, y_pred_proba)
    f1 = f1_score(y_test, y_pred)

    print("\nModel Performance:")
    print(f"ROC-AUC Score: {roc_auc:.4f}")
    print(f"F1 Score: {f1:.4f}")

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # Cross-validation
    cv_scores = cross_val_score(rf_model, X_train_scaled, y_train, cv=5, scoring='roc_auc')
    print(f"Cross-validation ROC-AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")

    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': feature_names,
        'importance': rf_model.feature_importances_
    }).sort_values('importance', ascending=False)

    print("\nTop 5 Feature Importances:")
    for i, row in feature_importance.head().iterrows():
        print(f"{row['feature']}: {row['importance']:.4f}")

    # Generate predictions for entire grid
    print("\n" + "="*60)
    print("GENERATING PREDICTIONS")
    print("="*60)

    X_all_scaled = scaler.transform(X)
    grid_df['prospectivity_score'] = rf_model.predict_proba(X_all_scaled)[:, 1]
    grid_df['prediction'] = rf_model.predict(X_all_scaled)

    # Classify prospectivity
    def classify_prospectivity(score):
        if score >= 0.8:
            return 'Very High'
        elif score >= 0.6:
            return 'High'
        elif score >= 0.4:
            return 'Moderate'
        elif score >= 0.2:
            return 'Low'
        else:
            return 'Very Low'

    grid_df['prospectivity_class'] = grid_df['prospectivity_score'].apply(classify_prospectivity)

    # Identify top targets
    high_probability = grid_df[grid_df['prospectivity_score'] >= 0.7]
    top_targets = high_probability.nlargest(10, 'prospectivity_score')

    print(f"Found {len(high_probability)} high-probability areas")
    print(f"Top 10 exploration targets identified")

    # Save results
    grid_df.to_csv('outputs/copper_prospectivity_results.csv', index=False)
    top_targets.to_csv('outputs/copper_exploration_targets.csv', index=False)

    print("\nResults saved:")
    print("- outputs/copper_prospectivity_results.csv")
    print("- outputs/copper_exploration_targets.csv")

    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print("Copper Prospectivity Model Results:")
    print(f"ROC-AUC Score: {roc_auc:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"Training samples: {len(X_train)}")
    print(f"Test samples: {len(X_test)}")
    print(f"High-probability areas found: {len(high_probability)}")
    print(f"Top exploration targets: {len(top_targets)}")

    print("\nTop 5 Exploration Targets:")
    for i, row in top_targets.head().iterrows():
        print(f"Target {i+1}: Lat {row['latitude']:.4f}, Lon {row['longitude']:.4f}, Score {row['prospectivity_score']:.4f}")

    print("\n✅ Pipeline completed successfully!")


if __name__ == '__main__':
    main()