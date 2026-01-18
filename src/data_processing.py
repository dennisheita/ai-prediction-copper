"""
Data Processing Module for Gold Prospectivity Prediction

This module handles loading, cleaning, and preprocessing of geological,
geochemical, and geophysical data for the gold prediction model.
"""

import pandas as pd
import numpy as np
import geopandas as gpd
from pathlib import Path
from typing import Tuple, Optional, List
import warnings
warnings.filterwarnings('ignore')


class DataProcessor:
    """
    Handles all data processing operations for the gold prospectivity model.
    """
    
    def __init__(self, data_dir: str = '../data'):
        """
        Initialize the DataProcessor.
        
        Args:
            data_dir: Path to the data directory
        """
        self.data_dir = Path(data_dir)
        self.raw_dir = self.data_dir / 'raw'
        self.processed_dir = self.data_dir / 'processed'
        self.external_dir = self.data_dir / 'external'
        
        # Create directories if they don't exist
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        
    def load_deposit_data(self, filepath: str) -> gpd.GeoDataFrame:
        """
        Load known gold deposit locations.
        
        Args:
            filepath: Path to the deposit data file (CSV or shapefile)
            
        Returns:
            GeoDataFrame with deposit locations
        """
        print(f"Loading deposit data from {filepath}...")
        
        if filepath.endswith('.csv'):
            df = pd.read_csv(filepath)
            # Assume columns: latitude, longitude, name, type
            gdf = gpd.GeoDataFrame(
                df,
                geometry=gpd.points_from_xy(df.longitude, df.latitude),
                crs='EPSG:4326'
            )
        elif filepath.endswith('.shp'):
            gdf = gpd.read_file(filepath)
        else:
            raise ValueError("Unsupported file format. Use CSV or shapefile.")
        
        print(f"Loaded {len(gdf)} deposit locations")
        return gdf
    
    def load_geochemical_data(self, filepath: str) -> pd.DataFrame:
        """
        Load geochemical sample data.
        
        Args:
            filepath: Path to geochemical data file
            
        Returns:
            DataFrame with geochemical data
        """
        print(f"Loading geochemical data from {filepath}...")
        
        df = pd.read_csv(filepath)
        print(f"Loaded {len(df)} geochemical samples")
        print(f"Columns: {', '.join(df.columns)}")
        
        return df
    
    def clean_geochemical_data(self, df: pd.DataFrame, 
                               elements: List[str]) -> pd.DataFrame:
        """
        Clean and preprocess geochemical data.
        
        Args:
            df: Raw geochemical dataframe
            elements: List of element columns to process
            
        Returns:
            Cleaned dataframe
        """
        print("Cleaning geochemical data...")
        
        df_clean = df.copy()
        
        # Handle missing values
        for element in elements:
            if element in df_clean.columns:
                # Replace negative values with NaN
                df_clean.loc[df_clean[element] < 0, element] = np.nan
                
                # Replace detection limit values (e.g., '<1' with half the limit)
                if df_clean[element].dtype == 'object':
                    # Convert strings like '<1' to numeric
                    df_clean[element] = pd.to_numeric(
                        df_clean[element].astype(str).str.replace('<', ''), 
                        errors='coerce'
                    ) / 2
                
                # Fill remaining NaNs with median
                median_val = df_clean[element].median()
                df_clean[element].fillna(median_val, inplace=True)
        
        # Remove duplicate samples at same location
        if 'latitude' in df_clean.columns and 'longitude' in df_clean.columns:
            df_clean = df_clean.drop_duplicates(subset=['latitude', 'longitude'])
        
        print(f"Cleaned data: {len(df_clean)} samples remaining")
        return df_clean
    
    def create_training_grid(self, 
                            bounds: Tuple[float, float, float, float],
                            resolution: float = 0.01) -> gpd.GeoDataFrame:
        """
        Create a regular grid for training/prediction.
        
        Args:
            bounds: (minx, miny, maxx, maxy) in degrees
            resolution: Grid cell size in degrees
            
        Returns:
            GeoDataFrame with grid cells
        """
        print(f"Creating training grid with resolution {resolution}°...")
        
        minx, miny, maxx, maxy = bounds
        
        # Create grid points
        x_coords = np.arange(minx, maxx, resolution)
        y_coords = np.arange(miny, maxy, resolution)
        
        xx, yy = np.meshgrid(x_coords, y_coords)
        
        # Flatten and create dataframe
        grid_df = pd.DataFrame({
            'longitude': xx.flatten(),
            'latitude': yy.flatten()
        })
        
        # Convert to GeoDataFrame
        grid_gdf = gpd.GeoDataFrame(
            grid_df,
            geometry=gpd.points_from_xy(grid_df.longitude, grid_df.latitude),
            crs='EPSG:4326'
        )
        
        print(f"Created grid with {len(grid_gdf)} points")
        return grid_gdf
    
    def label_training_data(self, 
                           grid: gpd.GeoDataFrame,
                           deposits: gpd.GeoDataFrame,
                           buffer_distance: float = 1000) -> gpd.GeoDataFrame:
        """
        Label grid points as positive (near deposits) or negative.
        
        Args:
            grid: Grid GeoDataFrame
            deposits: Known deposits GeoDataFrame
            buffer_distance: Buffer distance around deposits in meters
            
        Returns:
            Labeled grid GeoDataFrame
        """
        print("Labeling training data...")
        
        # Project to appropriate UTM zone for Namibia (UTM 33S)
        grid_proj = grid.to_crs('EPSG:32733')
        deposits_proj = deposits.to_crs('EPSG:32733')
        
        # Create buffer around deposits
        deposit_buffers = deposits_proj.buffer(buffer_distance)
        
        # Check which grid points fall within buffers
        grid_proj['gold_present'] = 0
        for buffer in deposit_buffers:
            grid_proj.loc[grid_proj.geometry.within(buffer), 'gold_present'] = 1
        
        # Convert back to WGS84
        grid_labeled = grid_proj.to_crs('EPSG:4326')
        
        n_positive = grid_labeled['gold_present'].sum()
        n_negative = len(grid_labeled) - n_positive
        
        print(f"Labeled data: {n_positive} positive, {n_negative} negative samples")
        print(f"Class imbalance ratio: 1:{n_negative/n_positive:.1f}")
        
        return grid_labeled
    
    def calculate_distance_to_deposits(self,
                                      grid: gpd.GeoDataFrame,
                                      deposits: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """
        Calculate distance from each grid point to nearest deposit.
        
        Args:
            grid: Grid GeoDataFrame
            deposits: Known deposits GeoDataFrame
            
        Returns:
            Grid with distance column added
        """
        print("Calculating distances to known deposits...")
        
        # Project to UTM for distance calculations
        grid_proj = grid.to_crs('EPSG:32733')
        deposits_proj = deposits.to_crs('EPSG:32733')
        
        # Calculate minimum distance to any deposit
        distances = []
        for idx, point in grid_proj.iterrows():
            min_dist = deposits_proj.geometry.distance(point.geometry).min()
            distances.append(min_dist)
        
        grid['dist_to_deposit_m'] = distances
        
        print(f"Distance range: {min(distances):.0f} - {max(distances):.0f} meters")
        return grid
    
    def save_processed_data(self, df: pd.DataFrame, filename: str):
        """
        Save processed data to file.
        
        Args:
            df: DataFrame to save
            filename: Output filename
        """
        output_path = self.processed_dir / filename
        df.to_csv(output_path, index=False)
        print(f"Saved processed data to {output_path}")
    
    def generate_synthetic_data(self, 
                               n_deposits: int = 10,
                               n_geochem_samples: int = 1000,
                               bounds: Tuple[float, float, float, float] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Generate synthetic data for testing (when real data is not available).
        
        Args:
            n_deposits: Number of synthetic deposits
            n_geochem_samples: Number of geochemical samples
            bounds: (minx, miny, maxx, maxy) for study area
            
        Returns:
            Tuple of (deposits_df, geochem_df)
        """
        print("Generating synthetic data for testing...")
        
        if bounds is None:
            # Default to Namibia region
            bounds = (15.0, -23.0, 18.0, -20.0)
        
        minx, miny, maxx, maxy = bounds
        
        # Generate synthetic deposits
        np.random.seed(42)
        deposits_df = pd.DataFrame({
            'name': [f'Deposit_{i}' for i in range(n_deposits)],
            'latitude': np.random.uniform(miny, maxy, n_deposits),
            'longitude': np.random.uniform(minx, maxx, n_deposits),
            'type': np.random.choice(['Mine', 'Prospect', 'Occurrence'], n_deposits)
        })
        
        # Generate synthetic geochemistry
        # Gold anomalies near deposits
        geochem_samples = []
        for i in range(n_geochem_samples):
            lat = np.random.uniform(miny, maxy)
            lon = np.random.uniform(minx, maxx)
            
            # Calculate distance to nearest deposit
            min_dist = np.min([
                np.sqrt((lat - d_lat)**2 + (lon - d_lon)**2)
                for d_lat, d_lon in zip(deposits_df.latitude, deposits_df.longitude)
            ])
            
            # Gold values inversely related to distance
            base_au = np.random.lognormal(1, 1)
            if min_dist < 0.1:  # Close to deposit
                au_ppb = base_au * np.random.uniform(5, 20)
            else:
                au_ppb = base_au
            
            geochem_samples.append({
                'sample_id': f'S{i:04d}',
                'latitude': lat,
                'longitude': lon,
                'Au_ppb': au_ppb,
                'As_ppm': np.random.lognormal(1, 1),
                'Cu_ppm': np.random.lognormal(3, 0.8),
                'Ag_ppm': np.random.lognormal(0, 0.5)
            })
        
        geochem_df = pd.DataFrame(geochem_samples)
        
        print(f"Generated {len(deposits_df)} deposits and {len(geochem_df)} samples")
        return deposits_df, geochem_df


if __name__ == '__main__':
    # Example usage
    processor = DataProcessor(data_dir='../data')
    
    # Generate synthetic data for testing
    deposits, geochem = processor.generate_synthetic_data()
    
    # Save synthetic data
    processor.save_processed_data(deposits, 'synthetic_deposits.csv')
    processor.save_processed_data(geochem, 'synthetic_geochemistry.csv')
    
    print("\nData processing module ready!")
