"""
Fast Copper Prospectivity Prediction

Minimal version for quick testing
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, f1_score, classification_report
from sklearn.preprocessing import StandardScaler


def main():
    print("FAST COPPER PROSPECTIVITY PREDICTION")

    # Load copper deposits
    deposits_df = pd.read_csv('data/raw/copper_deposits.csv')
    print(f"Loaded {len(deposits_df)} copper deposits")

    # Create small training grid (just around deposits)
    bounds = (
        deposits_df.longitude.min() - 0.2,
        deposits_df.latitude.min() - 0.2,
        deposits_df.longitude.max() + 0.2,
        deposits_df.latitude.max() + 0.2
    )

    # Create small grid (10x10 points)
    lat_points = np.linspace(bounds[1], bounds[3], 10)
    lon_points = np.linspace(bounds[0], bounds[2], 10)

    grid_points = []
    for lat in lat_points:
        for lon in lon_points:
            grid_points.append({'latitude': lat, 'longitude': lon})

    grid_df = pd.DataFrame(grid_points)
    print(f"Created grid with {len(grid_df)} points")

    # Label training data
    grid_coords = grid_df[['latitude', 'longitude']].values
    deposit_coords = deposits_df[['latitude', 'longitude']].values

    labels = []
    for grid_point in grid_coords:
        is_near = any(np.sqrt((grid_point[0] - dep[0])**2 + (grid_point[1] - dep[1])**2) <= 0.1
                     for dep in deposit_coords)
        labels.append(1 if is_near else 0)

    grid_df['copper_present'] = labels

    # Create simple features
    distances = []
    for grid_point in grid_coords:
        min_dist = min(np.sqrt((grid_point[0] - dep[0])**2 + (grid_point[1] - dep[1])**2)
                      for dep in deposit_coords)
        distances.append(min_dist)

    grid_df['dist_to_deposit'] = distances
    grid_df['lat_norm'] = (grid_df['latitude'] - grid_df['latitude'].mean()) / grid_df['latitude'].std()
    grid_df['lon_norm'] = (grid_df['longitude'] - grid_df['longitude'].mean()) / grid_df['longitude'].std()

    feature_names = ['dist_to_deposit', 'lat_norm', 'lon_norm']

    # Prepare data
    X = grid_df[feature_names]
    y = grid_df['copper_present']

    print(f"Features: {feature_names}")
    print(f"Positive samples: {y.sum()}, Negative samples: {len(y) - y.sum()}")

    # Split and train
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = RandomForestClassifier(n_estimators=50, random_state=42, class_weight='balanced')
    model.fit(X_train_scaled, y_train)

    # Evaluate
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]

    roc_auc = roc_auc_score(y_test, y_pred_proba)
    f1 = f1_score(y_test, y_pred)

    print(".4f")
    print(".4f")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

    # Feature importance
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)

    print("\nFeature Importance:")
    for _, row in importance_df.iterrows():
        print(".4f")

    # Generate predictions
    X_all_scaled = scaler.transform(X)
    grid_df['prospectivity_score'] = model.predict_proba(X_all_scaled)[:, 1]

    # Save results
    grid_df.to_csv('outputs/fast_copper_results.csv', index=False)

    # Top targets
    top_targets = grid_df.nlargest(5, 'prospectivity_score')
    print(f"\nTop 5 exploration targets:")
    for i, row in top_targets.iterrows():
        print("d")

    print("\n✅ Fast copper prospectivity completed!")


if __name__ == '__main__':
    main()