"""
Prediction and Visualization Module for Gold Prospectivity

Generates prospectivity maps and visualizations of model predictions.
"""

import pandas as pd
import numpy as np
import geopandas as gpd
import matplotlib.pyplot as plt
import seaborn as sns
import folium
from folium import plugins
import joblib
from pathlib import Path
from typing import Optional, Tuple
import warnings
warnings.filterwarnings('ignore')


class ProspectivityMapper:
    """
    Creates prospectivity maps and visualizations for gold exploration.
    """
    
    def __init__(self, model_path: str = None, output_dir: str = '../outputs'):
        """
        Initialize the prospectivity mapper.
        
        Args:
            model_path: Path to trained model file
            output_dir: Directory for outputs
        """
        self.model = None
        if model_path:
            self.load_model(model_path)
        
        self.output_dir = Path(output_dir)
        self.maps_dir = self.output_dir / 'maps'
        self.predictions_dir = self.output_dir / 'predictions'
        self.reports_dir = self.output_dir / 'reports'
        
        # Create directories
        for dir in [self.maps_dir, self.predictions_dir, self.reports_dir]:
            dir.mkdir(parents=True, exist_ok=True)
    
    def load_model(self, model_path: str):
        """Load a trained model."""
        self.model = joblib.load(model_path)
        print(f"Model loaded from {model_path}")
    
    def predict_prospectivity(self, 
                             grid_data: pd.DataFrame,
                             feature_cols: list) -> np.ndarray:
        """
        Predict prospectivity scores for grid points.
        
        Args:
            grid_data: DataFrame with features
            feature_cols: List of feature column names
            
        Returns:
            Array of prospectivity scores (probabilities)
        """
        if self.model is None:
            raise ValueError("No model loaded. Use load_model() first.")
        
        print("Generating prospectivity predictions...")
        
        X = grid_data[feature_cols]
        prospectivity_scores = self.model.predict_proba(X)[:, 1]
        
        print(f"Predictions complete!")
        print(f"  Mean prospectivity: {prospectivity_scores.mean():.3f}")
        print(f"  Max prospectivity: {prospectivity_scores.max():.3f}")
        print(f"  Min prospectivity: {prospectivity_scores.min():.3f}")
        
        return prospectivity_scores
    
    def classify_prospectivity(self, 
                              scores: np.ndarray,
                              thresholds: dict = None) -> np.ndarray:
        """
        Classify prospectivity scores into categories.
        
        Args:
            scores: Prospectivity scores
            thresholds: Dictionary of thresholds for classification
            
        Returns:
            Array of prospectivity classes
        """
        if thresholds is None:
            # Default thresholds based on percentiles
            thresholds = {
                'Very High': np.percentile(scores, 95),
                'High': np.percentile(scores, 75),
                'Moderate': np.percentile(scores, 50),
                'Low': 0
            }
        
        classes = np.full(len(scores), 'Very Low')
        
        for category, threshold in sorted(thresholds.items(), 
                                         key=lambda x: x[1], reverse=True):
            classes[scores >= threshold] = category
        
        print("\nProspectivity classification:")
        unique, counts = np.unique(classes, return_counts=True)
        for cat, count in zip(unique, counts):
            print(f"  {cat}: {count} ({count/len(classes)*100:.1f}%)")
        
        return classes
    
    def create_prospectivity_map(self,
                                 grid_gdf: gpd.GeoDataFrame,
                                 prospectivity_scores: np.ndarray,
                                 deposits: gpd.GeoDataFrame = None,
                                 save_path: str = None) -> plt.Figure:
        """
        Create static prospectivity map.
        
        Args:
            grid_gdf: Grid GeoDataFrame
            prospectivity_scores: Prospectivity scores
            deposits: Known deposits (optional)
            save_path: Path to save figure
            
        Returns:
            matplotlib Figure
        """
        print("\nCreating prospectivity map...")
        
        fig, ax = plt.subplots(figsize=(14, 12))
        
        # Plot prospectivity scores
        scatter = ax.scatter(
            grid_gdf.geometry.x,
            grid_gdf.geometry.y,
            c=prospectivity_scores,
            cmap='YlOrRd',
            s=50,
            alpha=0.7,
            edgecolors='none'
        )
        
        # Add known deposits if provided
        if deposits is not None:
            ax.scatter(
                deposits.geometry.x,
                deposits.geometry.y,
                c='blue',
                s=300,
                marker='*',
                edgecolors='white',
                linewidth=2,
                label='Known Deposits',
                zorder=5
            )
        
        # Colorbar
        cbar = plt.colorbar(scatter, ax=ax, label='Prospectivity Score')
        cbar.ax.tick_params(labelsize=10)
        
        # Labels and title
        ax.set_xlabel('Longitude', fontsize=14)
        ax.set_ylabel('Latitude', fontsize=14)
        ax.set_title('Gold Prospectivity Map - Namibia', 
                    fontsize=18, fontweight='bold', pad=20)
        
        if deposits is not None:
            ax.legend(loc='upper right', fontsize=12)
        
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Map saved to {save_path}")
        
        return fig
    
    def create_interactive_map(self,
                               grid_gdf: gpd.GeoDataFrame,
                               prospectivity_scores: np.ndarray,
                               prospectivity_classes: np.ndarray,
                               deposits: gpd.GeoDataFrame = None,
                               save_path: str = None) -> folium.Map:
        """
        Create interactive prospectivity map using Folium.
        
        Args:
            grid_gdf: Grid GeoDataFrame
            prospectivity_scores: Prospectivity scores
            prospectivity_classes: Prospectivity classifications
            deposits: Known deposits (optional)
            save_path: Path to save HTML file
            
        Returns:
            Folium map object
        """
        print("\nCreating interactive map...")
        
        # Calculate center
        center_lat = grid_gdf.geometry.y.mean()
        center_lon = grid_gdf.geometry.x.mean()
        
        # Create base map
        m = folium.Map(
            location=[center_lat, center_lon],
            zoom_start=7,
            tiles='OpenStreetMap'
        )
        
        # Add additional tile layers
        folium.TileLayer('Stamen Terrain').add_to(m)
        folium.TileLayer('CartoDB positron').add_to(m)
        
        # Color mapping for classes
        color_map = {
            'Very High': '#8B0000',
            'High': '#FF4500',
            'Moderate': '#FFA500',
            'Low': '#FFD700',
            'Very Low': '#F0E68C'
        }
        
        # Add prospectivity points (sample for performance)
        print("Adding prospectivity data to map...")
        
        # Sample points for performance (show top prospectivity areas)
        high_prospectivity_mask = prospectivity_scores > np.percentile(prospectivity_scores, 70)
        sample_indices = np.where(high_prospectivity_mask)[0]
        
        for idx in sample_indices[:1000]:  # Limit to 1000 points
            folium.CircleMarker(
                location=[grid_gdf.iloc[idx].geometry.y, grid_gdf.iloc[idx].geometry.x],
                radius=4,
                popup=f"Prospectivity: {prospectivity_scores[idx]:.3f}<br>Class: {prospectivity_classes[idx]}",
                color=color_map.get(prospectivity_classes[idx], 'gray'),
                fill=True,
                fillColor=color_map.get(prospectivity_classes[idx], 'gray'),
                fillOpacity=0.6
            ).add_to(m)
        
        # Add known deposits
        if deposits is not None:
            print("Adding known deposits...")
            for idx, row in deposits.iterrows():
                folium.Marker(
                    location=[row.geometry.y, row.geometry.x],
                    popup=f"<b>{row.get('name', 'Unknown')}</b><br>Type: {row.get('type', 'Deposit')}",
                    icon=folium.Icon(color='blue', icon='star', prefix='fa'),
                    tooltip=row.get('name', 'Deposit')
                ).add_to(m)
        
        # Add legend
        legend_html = f'''
        <div style="position: fixed; 
             bottom: 50px; right: 50px; width: 220px; 
             background-color: white; border:2px solid grey; z-index:9999; 
             font-size:14px; padding: 10px; opacity: 0.9;">
        <p style="margin-bottom: 10px;"><strong>Prospectivity</strong></p>
        <p style="margin: 5px;"><span style="color:{color_map.get('Very High', 'gray')};">●</span> Very High (Top 5%)</p>
        <p style="margin: 5px;"><span style="color:{color_map.get('High', 'gray')};">●</span> High (75-95%)</p>
        <p style="margin: 5px;"><span style="color:{color_map.get('Moderate', 'gray')};">●</span> Moderate (50-75%)</p>
        <p style="margin: 5px;"><span style="color:{color_map.get('Low', 'gray')};">●</span> Low (25-50%)</p>
        <p style="margin: 5px;"><span style="color:{color_map.get('Very Low', 'gray')};">●</span> Very Low (&lt;25%)</p>
        <p style="margin: 5px; margin-top: 10px;"><span style="color:blue;">★</span> Known Deposit</p>
        </div>
        '''
        m.get_root().html.add_child(folium.Element(legend_html))
        
        # Add layer control
        folium.LayerControl().add_to(m)
        
        if save_path:
            m.save(save_path)
            print(f"Interactive map saved to {save_path}")
        
        return m
    
    def identify_target_areas(self,
                             grid_gdf: gpd.GeoDataFrame,
                             prospectivity_scores: np.ndarray,
                             top_n: int = 10,
                             min_score: float = None) -> gpd.GeoDataFrame:
        """
        Identify top target areas for exploration.
        
        Args:
            grid_gdf: Grid GeoDataFrame
            prospectivity_scores: Prospectivity scores
            top_n: Number of top targets to identify
            min_score: Minimum prospectivity score threshold
            
        Returns:
            GeoDataFrame of target areas
        """
        print(f"\nIdentifying top {top_n} target areas...")
        
        # Add scores to grid
        grid_with_scores = grid_gdf.copy()
        grid_with_scores['prospectivity_score'] = prospectivity_scores
        
        # Filter by minimum score if provided
        if min_score:
            grid_with_scores = grid_with_scores[
                grid_with_scores['prospectivity_score'] >= min_score
            ]
        
        # Sort and get top targets
        targets = grid_with_scores.nlargest(top_n, 'prospectivity_score')
        
        # Add ranking
        targets['rank'] = range(1, len(targets) + 1)
        
        print("\nTop target areas:")
        for idx, row in targets.iterrows():
            print(f"  Rank {row['rank']}: "
                  f"Lat {row.geometry.y:.4f}, Lon {row.geometry.x:.4f}, "
                  f"Score {row['prospectivity_score']:.4f}")
        
        return targets
    
    def create_target_map(self,
                         grid_gdf: gpd.GeoDataFrame,
                         targets: gpd.GeoDataFrame,
                         deposits: gpd.GeoDataFrame = None,
                         save_path: str = None):
        """
        Create map highlighting target areas.
        
        Args:
            grid_gdf: Full grid
            targets: Target areas
            deposits: Known deposits
            save_path: Path to save map
        """
        fig, ax = plt.subplots(figsize=(14, 12))
        
        # Plot all grid points (light)
        ax.scatter(
            grid_gdf.geometry.x,
            grid_gdf.geometry.y,
            c='lightgray',
            s=10,
            alpha=0.3
        )
        
        # Plot target areas
        ax.scatter(
            targets.geometry.x,
            targets.geometry.y,
            c=targets['prospectivity_score'],
            cmap='Reds',
            s=500,
            alpha=0.8,
            edgecolors='black',
            linewidth=2,
            label='Target Areas'
        )
        
        # Add rank labels
        for idx, row in targets.iterrows():
            ax.annotate(
                f"{int(row['rank'])}",
                xy=(row.geometry.x, row.geometry.y),
                fontsize=12,
                fontweight='bold',
                ha='center',
                va='center'
            )
        
        # Add known deposits
        if deposits is not None:
            ax.scatter(
                deposits.geometry.x,
                deposits.geometry.y,
                c='blue',
                s=300,
                marker='*',
                edgecolors='white',
                linewidth=2,
                label='Known Deposits',
                zorder=5
            )
        
        ax.set_xlabel('Longitude', fontsize=14)
        ax.set_ylabel('Latitude', fontsize=14)
        ax.set_title('High-Priority Exploration Targets', 
                    fontsize=18, fontweight='bold', pad=20)
        ax.legend(loc='upper right', fontsize=12)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Target map saved to {save_path}")
        
        plt.show()
    
    def generate_report(self,
                       grid_gdf: gpd.GeoDataFrame,
                       prospectivity_scores: np.ndarray,
                       targets: gpd.GeoDataFrame,
                       save_path: str = None) -> pd.DataFrame:
        """
        Generate summary report of prospectivity analysis.
        
        Args:
            grid_gdf: Grid with all data
            prospectivity_scores: Scores
            targets: Target areas
            save_path: Path to save report
            
        Returns:
            Summary DataFrame
        """
        print("\nGenerating prospectivity report...")
        
        report = {
            'Total Area Analyzed (km²)': len(grid_gdf) * 0.01,  # Approximate
            'Mean Prospectivity': prospectivity_scores.mean(),
            'Median Prospectivity': np.median(prospectivity_scores),
            'Max Prospectivity': prospectivity_scores.max(),
            'High Prospectivity Areas (>75%)': (prospectivity_scores > np.percentile(prospectivity_scores, 75)).sum(),
            'Very High Prospectivity (>95%)': (prospectivity_scores > np.percentile(prospectivity_scores, 95)).sum(),
            'Top Targets Identified': len(targets)
        }
        
        report_df = pd.DataFrame([report]).T
        report_df.columns = ['Value']
        
        print("\n" + "="*60)
        print("PROSPECTIVITY ANALYSIS REPORT")
        print("="*60)
        print(report_df)
        print("="*60)
        
        if save_path:
            report_df.to_csv(save_path)
            print(f"\nReport saved to {save_path}")
        
        return report_df
    
    def save_predictions(self,
                        grid_gdf: gpd.GeoDataFrame,
                        prospectivity_scores: np.ndarray,
                        prospectivity_classes: np.ndarray,
                        filename: str = 'prospectivity_predictions.csv'):
        """
        Save predictions to file.
        
        Args:
            grid_gdf: Grid with features
            prospectivity_scores: Scores
            prospectivity_classes: Classes
            filename: Output filename
        """
        output_df = pd.DataFrame({
            'latitude': grid_gdf.geometry.y,
            'longitude': grid_gdf.geometry.x,
            'prospectivity_score': prospectivity_scores,
            'prospectivity_class': prospectivity_classes
        })
        
        output_path = self.predictions_dir / filename
        output_df.to_csv(output_path, index=False)
        print(f"\nPredictions saved to {output_path}")


if __name__ == '__main__':
    print("Prediction and visualization module ready!")
    print("\nExample usage:")
    print("  mapper = ProspectivityMapper('path/to/model.pkl')")
    print("  scores = mapper.predict_prospectivity(grid_data, feature_cols)")
    print("  mapper.create_prospectivity_map(grid_gdf, scores)")
