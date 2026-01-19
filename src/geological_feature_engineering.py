"""
Geological Feature Engineering Module for Copper Prospectivity Prediction

Creates predictive features from geological data instead of geochemical data.
"""

import pandas as pd
import numpy as np
import geopandas as gpd
from scipy.spatial import distance
from scipy.stats import zscore
from sklearn.preprocessing import StandardScaler
from typing import List, Tuple, Dict
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


class GeologicalFeatureEngineer:
    """
    Handles feature engineering for copper prospectivity modeling using geological data.
    """

    def __init__(self, geology_dir: str = '../data/geological data'):
        """Initialize the GeologicalFeatureEngineer."""
        self.geology_dir = Path(geology_dir)
        self.scaler = StandardScaler()
        self.feature_names = []

    def load_geological_data(self) -> Dict[str, gpd.GeoDataFrame]:
        """
        Load all geological datasets from the geology directory.

        Returns:
            Dictionary of geological datasets by type
        """
        geology_data = {}

        # Define file mappings
        file_mappings = {
            'faults': ['geo fault lines.geojson', 'faults.geojson'],
            'geology': ['geology.geojson'],
            'dykes': ['dykes.geojson', 'karoo dykes.geojson'],
            'etendeka': ['etendeka.geojson'],
            'sand_dunes': ['sand dune fields.geojson'],
            'topology': ['topology.geojson']
        }

        for geo_type, filenames in file_mappings.items():
            for filename in filenames:
                filepath = self.geology_dir / filename
                if filepath.exists():
                    try:
                        gdf = gpd.read_file(filepath)
                        if not gdf.empty:
                            geology_data[geo_type] = gdf
                            print(f"Loaded {geo_type}: {len(gdf)} features")
                            break
                    except Exception as e:
                        print(f"Error loading {filename}: {e}")
                        continue

        print(f"Successfully loaded {len(geology_data)} geological datasets")
        return geology_data

    def calculate_spatial_density(self,
                                   grid: gpd.GeoDataFrame,
                                   points: gpd.GeoDataFrame,
                                   radius: float = 5000,
                                   feature_name: str = 'density') -> gpd.GeoDataFrame:
        """
        Calculate spatial density of points around each grid location.
        """
        print(f"Calculating {feature_name} with radius {radius}m...")

        # Project to UTM for accurate distance calculations
        grid_proj = grid.to_crs('EPSG:32733')
        points_proj = points.to_crs('EPSG:32733')

        densities = []
        for idx, grid_point in grid_proj.iterrows():
            # Count points within radius
            count = sum(points_proj.geometry.distance(grid_point.geometry) <= radius)
            # Normalize by area (density per km²)
            area_km2 = (np.pi * (radius/1000)**2)
            density = count / area_km2 if area_km2 > 0 else 0
            densities.append(density)

        grid[feature_name] = densities
        print(f"Density range: {min(densities):.2f} - {max(densities):.2f} per km²")

        return grid

    def calculate_proximity_features(self,
                                    grid: gpd.GeoDataFrame,
                                    features: gpd.GeoDataFrame,
                                    feature_type: str = 'geological_feature') -> gpd.GeoDataFrame:
        """
        Calculate distance to nearest geological feature.
        """
        print(f"Calculating distance to nearest {feature_type}...")

        # Project to UTM
        grid_proj = grid.to_crs('EPSG:32733')
        features_proj = features.to_crs('EPSG:32733')

        distances = []
        for idx, grid_point in grid_proj.iterrows():
            min_dist = features_proj.geometry.distance(grid_point.geometry).min()
            distances.append(min_dist)

        feature_name = f'dist_to_{feature_type}_m'
        grid[feature_name] = distances

        # Also create inverse distance feature (higher values closer to feature)
        grid[f'inv_dist_to_{feature_type}'] = 1 / (np.array(distances) + 1)

        print(f"Distance range: {min(distances):.0f} - {max(distances):.0f} meters")

        return grid

    def add_geology_type_features(self,
                                  grid: gpd.GeoDataFrame,
                                  geology_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """
        Add geological unit type features to grid.
        """
        print("Adding geological unit type features...")

        # Project to UTM
        grid_proj = grid.to_crs('EPSG:32733')
        geology_proj = geology_gdf.to_crs('EPSG:32733')

        # Find which geological unit each grid point falls in
        geology_types = []
        for idx, grid_point in grid_proj.iterrows():
            # Find intersecting geological unit
            intersecting = geology_proj[geology_proj.geometry.contains(grid_point.geometry)]

            if len(intersecting) > 0:
                # Take the first intersecting unit
                geo_type = intersecting.iloc[0].get('type', 'unknown')
                geology_types.append(geo_type)
            else:
                geology_types.append('unknown')

        # Convert to dummy variables
        unique_types = list(set(geology_types))
        print(f"Found {len(unique_types)} geological types: {unique_types[:5]}...")

        for geo_type in unique_types[:10]:  # Limit to first 10 types to avoid too many features
            grid[f'geology_{geo_type}'] = [1 if gt == geo_type else 0 for gt in geology_types]

        return grid

    def add_structural_features(self,
                               grid: gpd.GeoDataFrame,
                               structural_data: Dict[str, gpd.GeoDataFrame]) -> gpd.GeoDataFrame:
        """
        Add structural geology features (faults, dykes, etc.).
        """
        print("Adding structural geology features...")

        # Proximity to faults
        if 'faults' in structural_data:
            grid = self.calculate_proximity_features(grid, structural_data['faults'], 'faults')

        # Proximity to dykes
        if 'dykes' in structural_data:
            grid = self.calculate_proximity_features(grid, structural_data['dykes'], 'dykes')

        # Fault density
        if 'faults' in structural_data:
            grid = self.calculate_spatial_density(grid, structural_data['faults'],
                                                radius=10000, feature_name='fault_density')

        # Dyke density
        if 'dykes' in structural_data:
            grid = self.calculate_spatial_density(grid, structural_data['dykes'],
                                                radius=10000, feature_name='dyke_density')

        return grid

    def add_terrain_features(self,
                            grid: gpd.GeoDataFrame,
                            terrain_data: Dict[str, gpd.GeoDataFrame]) -> gpd.GeoDataFrame:
        """
        Add terrain-related features.
        """
        print("Adding terrain features...")

        # Proximity to sand dunes (potential indicator of arid conditions)
        if 'sand_dunes' in terrain_data:
            grid = self.calculate_proximity_features(grid, terrain_data['sand_dunes'], 'sand_dunes')

        # Proximity to etendeka (volcanic province)
        if 'etendeka' in terrain_data:
            grid = self.calculate_proximity_features(grid, terrain_data['etendeka'], 'etendeka')

        return grid

    def create_geological_features(self,
                                  grid: gpd.GeoDataFrame,
                                  deposits: gpd.GeoDataFrame) -> Tuple[gpd.GeoDataFrame, List[str]]:
        """
        Create all geological features for the grid.

        Args:
            grid: Training grid GeoDataFrame
            deposits: Known copper deposits

        Returns:
            Tuple of (grid with features, feature names)
        """
        print("="*60)
        print("CREATING GEOLOGICAL FEATURES")
        print("="*60)

        # Load geological data
        geology_data = self.load_geological_data()

        # 1. Distance to known deposits
        grid = self.calculate_proximity_features(grid, deposits, 'copper_deposits')

        # 2. Deposit density
        grid = self.calculate_spatial_density(grid, deposits,
                                            radius=5000, feature_name='deposit_density')

        # 3. Geological unit features
        if 'geology' in geology_data:
            grid = self.add_geology_type_features(grid, geology_data['geology'])

        # 4. Structural features (faults, dykes)
        structural_types = ['faults', 'dykes']
        structural_data = {k: v for k, v in geology_data.items() if k in structural_types}
        if structural_data:
            grid = self.add_structural_features(grid, structural_data)

        # 5. Terrain features
        terrain_types = ['sand_dunes', 'etendeka', 'topology']
        terrain_data = {k: v for k, v in geology_data.items() if k in terrain_types}
        if terrain_data:
            grid = self.add_terrain_features(grid, terrain_data)

        # 6. Create additional derived features
        grid = self.create_derived_features(grid)

        # Get all feature names (exclude geometry and target variables)
        exclude_cols = ['geometry', 'gold_present', 'copper_present', 'latitude', 'longitude']
        feature_names = [col for col in grid.columns if col not in exclude_cols]

        print(f"\nCreated {len(feature_names)} features:")
        for i, name in enumerate(feature_names[:10]):
            print(f"  {i+1:2d}. {name}")
        if len(feature_names) > 10:
            print(f"   ... and {len(feature_names)-10} more")

        self.feature_names = feature_names
        return grid, feature_names

    def create_derived_features(self, grid: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """
        Create derived features from existing ones.
        """
        print("Creating derived features...")

        # Combine proximity features
        proximity_cols = [col for col in grid.columns if col.startswith('inv_dist_to_')]
        if len(proximity_cols) > 1:
            grid['combined_proximity'] = grid[proximity_cols].mean(axis=1)

        # Combine density features
        density_cols = [col for col in grid.columns if '_density' in col]
        if len(density_cols) > 1:
            grid['combined_density'] = grid[density_cols].mean(axis=1)

        # Create interaction features (if we have geology and structural data)
        geology_cols = [col for col in grid.columns if col.startswith('geology_')]
        if geology_cols and 'inv_dist_to_faults' in grid.columns:
            # Geology-fault interaction (simplified)
            grid['geology_fault_interaction'] = grid[geology_cols[0]] * grid['inv_dist_to_faults']

        return grid

    def preprocess_features(self, grid: gpd.GeoDataFrame, feature_names: List[str]) -> pd.DataFrame:
        """
        Preprocess features (scaling, outlier removal, etc.).
        """
        print("Preprocessing features...")

        # Extract feature matrix
        X = grid[feature_names].copy()

        # Handle missing values
        X = X.fillna(0)

        # Remove features with no variance
        variances = X.var()
        valid_features = variances[variances > 0].index.tolist()
        X = X[valid_features]

        # Scale features
        X_scaled = pd.DataFrame(
            self.scaler.fit_transform(X),
            columns=X.columns,
            index=X.index
        )

        print(f"Preprocessed {len(valid_features)} features")
        return X_scaled