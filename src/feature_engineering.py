"""
Feature Engineering Module for Gold Prospectivity Prediction

Creates predictive features from geological, geochemical, and geophysical data.
"""

import pandas as pd
import numpy as np
import geopandas as gpd
from scipy.spatial import distance
from scipy.stats import zscore
from sklearn.preprocessing import StandardScaler
from typing import List, Tuple
import warnings
warnings.filterwarnings('ignore')


class FeatureEngineer:
    """
    Handles feature engineering for gold prospectivity modeling.
    """
    
    def __init__(self):
        """Initialize the FeatureEngineer."""
        self.scaler = StandardScaler()
        self.feature_names = []
    
    def calculate_spatial_density(self, 
                                   grid: gpd.GeoDataFrame,
                                   points: gpd.GeoDataFrame,
                                   radius: float = 5000,
                                   feature_name: str = 'density') -> gpd.GeoDataFrame:
        """
        Calculate spatial density of points around each grid location.
        
        Args:
            grid: Grid GeoDataFrame
            points: Points to calculate density from
            radius: Search radius in meters
            feature_name: Name for the density feature
            
        Returns:
            Grid with density feature added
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
            density = count / area_km2
            densities.append(density)
        
        grid[feature_name] = densities
        print(f"Density range: {min(densities):.2f} - {max(densities):.2f} per km²")
        
        return grid
    
    def calculate_proximity_features(self,
                                    grid: gpd.GeoDataFrame,
                                    features: gpd.GeoDataFrame,
                                    feature_type: str = 'fault') -> gpd.GeoDataFrame:
        """
        Calculate distance to nearest geological feature.
        
        Args:
            grid: Grid GeoDataFrame
            features: GeoDataFrame of geological features (faults, contacts, etc.)
            feature_type: Type of feature for naming
            
        Returns:
            Grid with proximity feature added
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
    
    def add_geochemical_features(self,
                                 grid: gpd.GeoDataFrame,
                                 geochem_df: pd.DataFrame,
                                 elements: List[str],
                                 interpolation_method: str = 'nearest',
                                 search_radius: float = 5000) -> gpd.GeoDataFrame:
        """
        Add geochemical values to grid using spatial interpolation.
        
        Args:
            grid: Grid GeoDataFrame
            geochem_df: Geochemical data with lat, lon, and element columns
            elements: List of element columns to interpolate
            interpolation_method: Method for interpolation ('nearest', 'idw')
            search_radius: Search radius for interpolation in meters
            
        Returns:
            Grid with geochemical features added
        """
        print(f"Adding geochemical features: {', '.join(elements)}...")
        
        # Convert geochem to GeoDataFrame
        geochem_gdf = gpd.GeoDataFrame(
            geochem_df,
            geometry=gpd.points_from_xy(geochem_df.longitude, geochem_df.latitude),
            crs='EPSG:4326'
        )
        
        # Project to UTM
        grid_proj = grid.to_crs('EPSG:32733')
        geochem_proj = geochem_gdf.to_crs('EPSG:32733')
        
        for element in elements:
            if element not in geochem_df.columns:
                print(f"Warning: {element} not found in geochemical data")
                continue
            
            values = []
            for idx, grid_point in grid_proj.iterrows():
                if interpolation_method == 'nearest':
                    # Find nearest sample
                    distances = geochem_proj.geometry.distance(grid_point.geometry)
                    nearest_idx = distances.idxmin()
                    value = geochem_df.loc[nearest_idx, element]
                
                elif interpolation_method == 'idw':
                    # Inverse Distance Weighting
                    distances = geochem_proj.geometry.distance(grid_point.geometry)
                    within_radius = distances <= search_radius
                    
                    if within_radius.sum() == 0:
                        # No samples within radius, use global median
                        value = geochem_df[element].median()
                    else:
                        # IDW interpolation
                        nearby_distances = distances[within_radius]
                        nearby_values = geochem_df.loc[within_radius, element]
                        weights = 1 / (nearby_distances + 1e-10)
                        value = (nearby_values * weights).sum() / weights.sum()
                
                values.append(value)
            
            grid[element] = values
            
            # Also add log-transformed version for log-normal distributions
            grid[f'log_{element}'] = np.log10(np.array(values) + 0.1)
        
        print(f"Added {len(elements)} geochemical features")
        return grid
    
    def calculate_terrain_features(self,
                                   grid: gpd.GeoDataFrame,
                                   elevation_data: np.ndarray = None) -> gpd.GeoDataFrame:
        """
        Calculate terrain-derived features (elevation, slope, aspect).
        
        Args:
            grid: Grid GeoDataFrame
            elevation_data: Optional elevation raster data
            
        Returns:
            Grid with terrain features
        """
        print("Calculating terrain features...")
        
        if elevation_data is None:
            # Generate synthetic elevation for demonstration
            # In practice, use real DEM data
            np.random.seed(42)
            elevation = np.random.uniform(500, 2000, len(grid))
            grid['elevation_m'] = elevation
            
            # Synthetic slope
            grid['slope_deg'] = np.random.uniform(0, 30, len(grid))
            
            # Synthetic aspect
            grid['aspect_deg'] = np.random.uniform(0, 360, len(grid))
        else:
            # Use actual elevation data
            # Implementation would involve raster sampling
            pass
        
        print("Terrain features added")
        return grid
    
    def create_geochemical_ratios(self,
                                  grid: gpd.GeoDataFrame,
                                  element_pairs: List[Tuple[str, str]]) -> gpd.GeoDataFrame:
        """
        Create element ratio features (e.g., Au/Ag, Cu/Zn).
        
        Args:
            grid: Grid GeoDataFrame
            element_pairs: List of (numerator, denominator) element pairs
            
        Returns:
            Grid with ratio features added
        """
        print("Creating geochemical ratios...")
        
        for elem1, elem2 in element_pairs:
            if elem1 in grid.columns and elem2 in grid.columns:
                ratio_name = f'{elem1}_to_{elem2}_ratio'
                grid[ratio_name] = grid[elem1] / (grid[elem2] + 1e-10)
                print(f"Created {ratio_name}")
        
        return grid
    
    def create_anomaly_scores(self,
                             grid: gpd.GeoDataFrame,
                             elements: List[str],
                             method: str = 'zscore') -> gpd.GeoDataFrame:
        """
        Create anomaly scores for geochemical elements.
        
        Args:
            grid: Grid GeoDataFrame
            elements: Elements to calculate anomalies for
            method: Method for anomaly calculation ('zscore', 'percentile')
            
        Returns:
            Grid with anomaly scores added
        """
        print(f"Calculating anomaly scores using {method} method...")
        
        for element in elements:
            if element not in grid.columns:
                continue
            
            if method == 'zscore':
                # Z-score anomaly
                scores = zscore(grid[element])
                grid[f'{element}_anomaly'] = scores
            
            elif method == 'percentile':
                # Percentile rank
                percentiles = grid[element].rank(pct=True) * 100
                grid[f'{element}_percentile'] = percentiles
            
            print(f"Created anomaly score for {element}")
        
        return grid
    
    def create_interaction_features(self,
                                   grid: gpd.GeoDataFrame,
                                   feature_pairs: List[Tuple[str, str]]) -> gpd.GeoDataFrame:
        """
        Create interaction features between existing features.
        
        Args:
            grid: Grid GeoDataFrame
            feature_pairs: List of feature pairs to interact
            
        Returns:
            Grid with interaction features
        """
        print("Creating interaction features...")
        
        for feat1, feat2 in feature_pairs:
            if feat1 in grid.columns and feat2 in grid.columns:
                interaction_name = f'{feat1}_x_{feat2}'
                grid[interaction_name] = grid[feat1] * grid[feat2]
        
        return grid
    
    def normalize_features(self,
                          grid: gpd.GeoDataFrame,
                          features_to_normalize: List[str]) -> gpd.GeoDataFrame:
        """
        Normalize features using StandardScaler.
        
        Args:
            grid: Grid GeoDataFrame
            features_to_normalize: List of feature columns to normalize
            
        Returns:
            Grid with normalized features
        """
        print("Normalizing features...")
        
        available_features = [f for f in features_to_normalize if f in grid.columns]
        
        if len(available_features) > 0:
            grid[available_features] = self.scaler.fit_transform(grid[available_features])
            print(f"Normalized {len(available_features)} features")
        
        return grid
    
    def get_feature_names(self, grid: gpd.GeoDataFrame, 
                         exclude_cols: List[str] = None) -> List[str]:
        """
        Get list of feature column names.
        
        Args:
            grid: Grid GeoDataFrame
            exclude_cols: Columns to exclude (e.g., 'geometry', 'latitude', 'longitude')
            
        Returns:
            List of feature names
        """
        if exclude_cols is None:
            exclude_cols = ['geometry', 'latitude', 'longitude', 'gold_present']
        
        feature_names = [col for col in grid.columns if col not in exclude_cols]
        self.feature_names = feature_names
        
        return feature_names
    
    def create_all_features(self,
                           grid: gpd.GeoDataFrame,
                           deposits: gpd.GeoDataFrame,
                           geochem_df: pd.DataFrame,
                           elements: List[str]) -> Tuple[gpd.GeoDataFrame, List[str]]:
        """
        Create all features in one pipeline.
        
        Args:
            grid: Grid GeoDataFrame
            deposits: Known deposits
            geochem_df: Geochemical data
            elements: Elements to use
            
        Returns:
            Tuple of (grid with features, feature names)
        """
        print("="*60)
        print("FEATURE ENGINEERING PIPELINE")
        print("="*60)
        
        # 1. Proximity to deposits
        grid = self.calculate_proximity_features(grid, deposits, 'deposit')
        
        # 2. Deposit density
        grid = self.calculate_spatial_density(grid, deposits, radius=10000, 
                                              feature_name='deposit_density')
        
        # 3. Geochemical features
        grid = self.add_geochemical_features(grid, geochem_df, elements)
        
        # 4. Terrain features
        grid = self.calculate_terrain_features(grid)
        
        # 5. Geochemical anomalies
        grid = self.create_anomaly_scores(grid, elements)
        
        # 6. Get feature names
        feature_names = self.get_feature_names(grid)
        
        print("="*60)
        print(f"Total features created: {len(feature_names)}")
        print("="*60)
        
        return grid, feature_names


if __name__ == '__main__':
    print("Feature engineering module ready!")
