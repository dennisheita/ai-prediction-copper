"""
Run Gold Prospectivity Prediction with Real Namibia Data

This script uses your actual gold deposit data from GeoJSON.
"""

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent / 'src'))

from data_loader import NamibiaDataLoader
from data_processing import DataProcessor
from feature_engineering import FeatureEngineer
from model_training import GoldProspectivityModel
from prediction import ProspectivityMapper

import warnings
warnings.filterwarnings('ignore')


def main():
    """
    Main pipeline using real Namibia gold deposit data.
    """
    
    print("="*70)
    print("GOLD PROSPECTIVITY PREDICTION - REAL NAMIBIA DATA")
    print("="*70)
    
    # -------------------------------------------------------------------------
    # STEP 1: LOAD REAL DATA
    # -------------------------------------------------------------------------
    print("\n" + "="*70)
    print("STEP 1: LOADING REAL GOLD DEPOSIT DATA")
    print("="*70)
    
    loader = NamibiaDataLoader(data_dir='data/raw')
    
    try:
        # Load your GeoJSON data
        deposits_gdf = loader.load_gold_geojson('gold_deposits.geojson')
        
        # Convert to CSV for easier processing
        deposits_df = loader.convert_to_csv(deposits_gdf)
        
        # Get study area bounds
        bounds = loader.get_study_area_bounds(deposits_gdf, buffer_deg=1.0)
        
        # Create synthetic geochemistry (until you have real data)
        geochem_df = loader.create_sample_geochemistry(
            bounds, 
            deposits_gdf, 
            n_samples=1000
        )
        
    except FileNotFoundError as e:
        print(f"\n❌ Error: {e}")
        print("\nPlease ensure your gold_deposits.geojson file is in data/raw/")
        return
    
    # -------------------------------------------------------------------------
    # STEP 2: PROCESS DATA
    # -------------------------------------------------------------------------
    print("\n" + "="*70)
    print("STEP 2: PROCESSING DATA")
    print("="*70)
    
    processor = DataProcessor(data_dir='data')
    
    # Create training grid focused on your deposits
    grid_gdf = processor.create_training_grid(bounds, resolution=0.05)
    print(f"\nCreated grid with {len(grid_gdf)} points covering deposit area")
    
    # Label training data
    grid_gdf = processor.label_training_data(
        grid_gdf, 
        deposits_gdf, 
        buffer_distance=2000  # 2km buffer around deposits
    )
    
    # -------------------------------------------------------------------------
    # STEP 3: FEATURE ENGINEERING
    # -------------------------------------------------------------------------
    print("\n" + "="*70)
    print("STEP 3: FEATURE ENGINEERING")
    print("="*70)
    
    engineer = FeatureEngineer()
    
    elements = ['Au_ppb', 'As_ppm', 'Cu_ppm', 'Ag_ppm']
    grid_gdf, feature_names = engineer.create_all_features(
        grid_gdf, 
        deposits_gdf, 
        geochem_df, 
        elements
    )
    
    # Save processed grid
    grid_gdf.to_csv('data/processed/grid_namibia_real.csv', index=False)
    print(f"\n✅ Processed data saved to data/processed/grid_namibia_real.csv")
    
    # -------------------------------------------------------------------------
    # STEP 4: MODEL TRAINING
    # -------------------------------------------------------------------------
    print("\n" + "="*70)
    print("STEP 4: TRAINING MACHINE LEARNING MODELS")
    print("="*70)
    
    # Prepare features and target
    X = grid_gdf[feature_names]
    y = grid_gdf['gold_present']
    
    # Initialize trainer
    trainer = GoldProspectivityModel(output_dir='models')
    
    # Split data
    X_train, X_test, y_train, y_test = trainer.prepare_data(X, y, test_size=0.25)
    
    # Handle class imbalance
    X_train_balanced, y_train_balanced = trainer.handle_class_imbalance(
        X_train, y_train, method='smote'
    )
    
    # Train models
    print("\nTraining models (this may take a few minutes)...")
    trainer.train_random_forest(X_train_balanced, y_train_balanced, n_estimators=150)
    trainer.train_xgboost(X_train_balanced, y_train_balanced, n_estimators=150)
    trainer.train_lightgbm(X_train_balanced, y_train_balanced, n_estimators=150)
    
    # Evaluate models
    print("\n" + "="*70)
    print("MODEL EVALUATION")
    print("="*70)
    
    for model_name, model in trainer.models.items():
        trainer.evaluate_model(model, model_name, X_test, y_test)
    
    # Compare models
    comparison = trainer.compare_models(save_path='outputs/reports/model_comparison_namibia.png')
    
    # Plot ROC curves
    trainer.plot_roc_curves(X_test, y_test, save_path='outputs/reports/roc_curves_namibia.png')
    
    # Feature importance
    if trainer.best_model_name in ['RandomForest', 'XGBoost', 'LightGBM']:
        trainer.plot_feature_importance(
            trainer.best_model,
            feature_names,
            trainer.best_model_name,
            top_n=15,
            save_path=f'outputs/reports/feature_importance_namibia_{trainer.best_model_name}.png'
        )
    
    # Save best model
    model_path = trainer.save_model()
    
    # -------------------------------------------------------------------------
    # STEP 5: PREDICTION AND VISUALIZATION
    # -------------------------------------------------------------------------
    print("\n" + "="*70)
    print("STEP 5: GENERATING PROSPECTIVITY MAPS")
    print("="*70)
    
    mapper = ProspectivityMapper(model_path=str(model_path), output_dir='outputs')
    
    # Predict prospectivity
    prospectivity_scores = mapper.predict_prospectivity(grid_gdf, feature_names)
    prospectivity_classes = mapper.classify_prospectivity(prospectivity_scores)
    
    grid_gdf['prospectivity_score'] = prospectivity_scores
    grid_gdf['prospectivity_class'] = prospectivity_classes
    
    # Create static map
    mapper.create_prospectivity_map(
        grid_gdf,
        prospectivity_scores,
        deposits_gdf,
        save_path='outputs/maps/namibia_prospectivity_map.png'
    )
    
    # Create interactive map
    mapper.create_interactive_map(
        grid_gdf,
        prospectivity_scores,
        prospectivity_classes,
        deposits_gdf,
        save_path='outputs/maps/namibia_interactive_map.html'
    )
    
    # Identify exploration targets
    targets = mapper.identify_target_areas(
        grid_gdf,
        prospectivity_scores,
        top_n=15,
        min_score=0.5
    )
    
    # Create target map
    mapper.create_target_map(
        grid_gdf,
        targets,
        deposits_gdf,
        save_path='outputs/maps/namibia_exploration_targets.png'
    )
    
    # Generate report
    mapper.generate_report(
        grid_gdf,
        prospectivity_scores,
        targets,
        save_path='outputs/reports/namibia_prospectivity_report.csv'
    )
    
    # Save predictions
    mapper.save_predictions(
        grid_gdf,
        prospectivity_scores,
        prospectivity_classes,
        filename='namibia_predictions.csv'
    )
    
    # Save exploration targets
    targets.to_csv('outputs/predictions/namibia_exploration_targets.csv', index=False)
    
    # -------------------------------------------------------------------------
    # SUMMARY
    # -------------------------------------------------------------------------
    print("\n" + "="*70)
    print("🎉 ANALYSIS COMPLETE!")
    print("="*70)
    print("\n📍 Your Gold Deposits:")
    for idx, row in deposits_gdf.iterrows():
        print(f"   • {row['name']}")
    
    print(f"\n📊 Model Performance:")
    print(f"   Best Model: {trainer.best_model_name}")
    print(f"   ROC-AUC: {trainer.results[trainer.best_model_name]['roc_auc']:.3f}")
    print(f"   F1 Score: {trainer.results[trainer.best_model_name]['f1_score']:.3f}")
    
    print(f"\n🎯 Top Exploration Targets: {len(targets)}")
    print("\n   Rank | Latitude  | Longitude | Score")
    print("   " + "-"*45)
    for idx, row in targets.head(5).iterrows():
        print(f"   {int(row['rank']):4d} | {row['latitude']:9.4f} | {row['longitude']:9.4f} | {row['prospectivity_score']:.3f}")
    
    print("\n📁 Output Files:")
    print("   🗺️  Interactive Map: outputs/maps/namibia_interactive_map.html")
    print("   📊 Prospectivity Map: outputs/maps/namibia_prospectivity_map.png")
    print("   🎯 Target Map: outputs/maps/namibia_exploration_targets.png")
    print("   📋 Predictions: outputs/predictions/namibia_predictions.csv")
    print("   📈 Reports: outputs/reports/")
    print(f"   💾 Model: {model_path}")
    
    print("\n" + "="*70)
    print("✅ Ready to explore! Open the interactive map to see results.")
    print("="*70)
    
    print("\n💡 Next Steps:")
    print("   1. Open: outputs/maps/namibia_interactive_map.html")
    print("   2. Review: outputs/predictions/namibia_exploration_targets.csv")
    print("   3. Add real geochemical data to improve predictions")
    print("   4. Validate high-priority targets with field work")


if __name__ == '__main__':
    main()
