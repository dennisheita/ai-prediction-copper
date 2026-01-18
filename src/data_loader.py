"""
Data Loader for Real Namibia Gold Deposit Data

Loads and converts GeoJSON and other formats to the format expected by the model.
"""

import pandas as pd
import geopandas as gpd
import json
from pathlib import Path
from typing import Tuple


class NamibiaDataLoader:
    """
    Specialized loader for Namibia gold deposit data.
    """
    
    def __init__(self, data_dir: str = 'data/raw'):
        """Initialize the data loader."""
        self.data_dir = Path(data_dir)
    
    def load_gold_geojson(self, filepath: str = 'gold_deposits.geojson') -> gpd.GeoDataFrame:
        """
        Load gold deposits from GeoJSON file.
        
        Args:
            filepath: Path to GeoJSON file
            
        Returns:
            GeoDataFrame with gold deposits
        """
        full_path = self.data_dir / filepath
        print(f"Loading gold deposits from {full_path}...")
        
        # Load GeoJSON
        gdf = gpd.read_file(full_path)
        
        # Extract coordinates from geometry
        gdf['longitude'] = gdf.geometry.x
        gdf['latitude'] = gdf.geometry.y
        
        # Rename columns for consistency
        if 'type' in gdf.columns:
            gdf['deposit_type'] = gdf['type']
        
        # Create a simplified type field
        if 'deposit_type' in gdf.columns:
            gdf['type'] = gdf['deposit_type'].apply(self._classify_deposit_type)
        else:
            gdf['type'] = 'Occurrence'
        
        print(f"✅ Loaded {len(gdf)} gold deposit locations")
        print(f"\nDeposit summary:")
        print(gdf['type'].value_counts())
        
        print(f"\nSpatial extent:")
        print(f"  Latitude: {gdf['latitude'].min():.3f}° to {gdf['latitude'].max():.3f}°")
        print(f"  Longitude: {gdf['longitude'].min():.3f}° to {gdf['longitude'].max():.3f}°")
        
        print(f"\nDeposit names:")
        for idx, row in gdf.iterrows():
            print(f"  - {row['name']} ({row['type']}) at {row['latitude']:.3f}°, {row['longitude']:.3f}°")
        
        return gdf
    
    def _classify_deposit_type(self, deposit_type: str) -> str:
        """
        Classify deposit type into simplified categories.
        
        Args:
            deposit_type: Original deposit type
            
        Returns:
            Simplified category
        """
        if pd.isna(deposit_type):
            return 'Occurrence'
        
        deposit_type = str(deposit_type).lower()
        
        if 'mine' in deposit_type or 'mining' in deposit_type:
            return 'Mine'
        elif 'vein' in deposit_type or 'lode' in deposit_type:
            return 'Prospect'
        elif 'placer' in deposit_type or 'alluvial' in deposit_type:
            return 'Placer'
        else:
            return 'Occurrence'
    
    def convert_to_csv(self, gdf: gpd.GeoDataFrame, output_file: str = 'gold_deposits.csv') -> pd.DataFrame:
        """
        Convert GeoDataFrame to CSV format.
        
        Args:
            gdf: GeoDataFrame with deposits
            output_file: Output filename
            
        Returns:
            DataFrame
        """
        output_path = self.data_dir.parent / 'processed' / output_file
        
        # Create simplified DataFrame
        df = pd.DataFrame({
            'name': gdf['name'],
            'latitude': gdf['latitude'],
            'longitude': gdf['longitude'],
            'type': gdf['type'],
            'deposit_type': gdf.get('deposit_type', 'unspecified'),
            'commodities': gdf.get('comm1', 'Au-gold')
        })
        
        df.to_csv(output_path, index=False)
        print(f"\n✅ Converted data saved to {output_path}")
        
        return df
    
    def get_study_area_bounds(self, gdf: gpd.GeoDataFrame, buffer_deg: float = 0.5) -> Tuple[float, float, float, float]:
        """
        Get bounding box for study area with buffer.
        
        Args:
            gdf: GeoDataFrame with deposits
            buffer_deg: Buffer in degrees to add around deposits
            
        Returns:
            (min_lon, min_lat, max_lon, max_lat)
        """
        min_lon = gdf['longitude'].min() - buffer_deg
        max_lon = gdf['longitude'].max() + buffer_deg
        min_lat = gdf['latitude'].min() - buffer_deg
        max_lat = gdf['latitude'].max() + buffer_deg
        
        bounds = (min_lon, min_lat, max_lon, max_lat)
        
        print(f"\nStudy area bounds (with {buffer_deg}° buffer):")
        print(f"  Longitude: {min_lon:.3f}° to {max_lon:.3f}°")
        print(f"  Latitude: {min_lat:.3f}° to {max_lat:.3f}°")
        
        return bounds
    
    def create_sample_geochemistry(self, 
                                   bounds: Tuple[float, float, float, float],
                                   deposits_gdf: gpd.GeoDataFrame,
                                   n_samples: int = 500) -> pd.DataFrame:
        """
        Create synthetic geochemistry data for the study area.
        This is a temporary solution until real geochemical data is available.
        
        Args:
            bounds: Study area bounds
            deposits_gdf: Known deposits
            n_samples: Number of samples to generate
            
        Returns:
            DataFrame with synthetic geochemistry
        """
        import numpy as np
        
        print(f"\n⚠️  Generating {n_samples} synthetic geochemical samples...")
        print("    (Replace with real data when available)")
        
        min_lon, min_lat, max_lon, max_lat = bounds
        
        np.random.seed(42)
        
        samples = []
        for i in range(n_samples):
            lat = np.random.uniform(min_lat, max_lat)
            lon = np.random.uniform(min_lon, max_lon)
            
            # Calculate distance to nearest deposit
            min_dist = np.min([
                np.sqrt((lat - d_lat)**2 + (lon - d_lon)**2)
                for d_lat, d_lon in zip(deposits_gdf.latitude, deposits_gdf.longitude)
            ])
            
            # Gold values inversely related to distance
            base_au = np.random.lognormal(1, 1)
            if min_dist < 0.1:  # Close to deposit
                au_ppb = base_au * np.random.uniform(5, 20)
            else:
                au_ppb = base_au
            
            samples.append({
                'sample_id': f'NAM{i:04d}',
                'latitude': lat,
                'longitude': lon,
                'Au_ppb': au_ppb,
                'As_ppm': np.random.lognormal(1, 1),
                'Cu_ppm': np.random.lognormal(3, 0.8),
                'Ag_ppm': np.random.lognormal(0, 0.5)
            })
        
        geochem_df = pd.DataFrame(samples)
        
        # Save to processed folder
        output_path = self.data_dir.parent / 'processed' / 'geochemistry_synthetic.csv'
        geochem_df.to_csv(output_path, index=False)
        print(f"✅ Synthetic geochemistry saved to {output_path}")
        
        return geochem_df


if __name__ == '__main__':
    # Test the loader
    loader = NamibiaDataLoader()
    
    try:
        deposits_gdf = loader.load_gold_geojson('gold_deposits.geojson')
        deposits_df = loader.convert_to_csv(deposits_gdf)
        bounds = loader.get_study_area_bounds(deposits_gdf)
        geochem_df = loader.create_sample_geochemistry(bounds, deposits_gdf)
        
        print("\n" + "="*60)
        print("✅ Data loading successful!")
        print("="*60)
        
    except FileNotFoundError:
        print("\n⚠️  gold_deposits.geojson not found in data/raw/")
        print("    Please upload your complete GeoJSON file there first.")
