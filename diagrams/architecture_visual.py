"""
Visual Architecture Diagrams for Gold Prospectivity Model

Creates visual representations of the ML architecture.
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np


def create_pipeline_diagram():
    """Create visual pipeline diagram."""
    
    fig, ax = plt.subplots(figsize=(14, 18))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 20)
    ax.axis('off')
    
    # Title
    ax.text(5, 19.5, 'Gold Prospectivity ML Pipeline', 
            ha='center', fontsize=20, fontweight='bold')
    
    # Define stages
    stages = [
        {
            'y': 18,
            'title': 'DATA INPUT',
            'items': ['Gold Deposits', 'Geochemistry', 'Geology', 'Geophysics'],
            'color': '#e3f2fd'
        },
        {
            'y': 15.5,
            'title': 'PREPROCESSING',
            'items': ['Clean Data', 'Grid Creation', 'Label Generation'],
            'color': '#fff3e0'
        },
        {
            'y': 13,
            'title': 'FEATURE ENGINEERING',
            'items': ['Spatial Features', 'Geochemical Features', 'Terrain Features', 'Interactions'],
            'color': '#f3e5f5'
        },
        {
            'y': 10,
            'title': 'CLASS IMBALANCE',
            'items': ['SMOTE', 'Oversampling', 'Class Weights'],
            'color': '#ffebee'
        },
        {
            'y': 7.5,
            'title': 'MODEL TRAINING',
            'items': ['Random Forest', 'XGBoost', 'LightGBM', 'SVM'],
            'color': '#e8f5e9'
        },
        {
            'y': 5,
            'title': 'EVALUATION',
            'items': ['ROC-AUC', 'F1 Score', 'Cross-Validation'],
            'color': '#fff9c4'
        },
        {
            'y': 2.5,
            'title': 'PREDICTION',
            'items': ['Prospectivity Scores', 'Target Identification', 'Visualization'],
            'color': '#e0f2f1'
        }
    ]
    
    # Draw stages
    for stage in stages:
        # Box
        box = FancyBboxPatch(
            (0.5, stage['y'] - 0.5), 9, 1.8,
            boxstyle="round,pad=0.1",
            facecolor=stage['color'],
            edgecolor='black',
            linewidth=2
        )
        ax.add_patch(box)
        
        # Title
        ax.text(5, stage['y'] + 1, stage['title'],
                ha='center', fontsize=14, fontweight='bold')
        
        # Items
        item_text = ' • '.join(stage['items'])
        ax.text(5, stage['y'] + 0.3, item_text,
                ha='center', fontsize=10)
        
        # Arrow to next stage (except last)
        if stage['y'] > 3:
            arrow = FancyArrowPatch(
                (5, stage['y'] - 0.6), (5, stage['y'] - 1.3),
                arrowstyle='->,head_width=0.4,head_length=0.4',
                color='black',
                linewidth=2
            )
            ax.add_patch(arrow)
    
    plt.tight_layout()
    plt.savefig('../outputs/reports/architecture_pipeline.png', dpi=300, bbox_inches='tight')
    print("✅ Pipeline diagram saved to outputs/reports/architecture_pipeline.png")
    plt.close()


def create_model_comparison_diagram():
    """Create model comparison diagram."""
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    fig.suptitle('Machine Learning Models Comparison', fontsize=18, fontweight='bold')
    
    models = [
        {
            'name': 'Random Forest',
            'type': 'Bagging Ensemble',
            'trees': 'Parallel',
            'depth': 'Deep (20)',
            'speed': 'Medium',
            'accuracy': 'High',
            'interpretability': 'Good'
        },
        {
            'name': 'XGBoost',
            'type': 'Boosting Ensemble',
            'trees': 'Sequential',
            'depth': 'Shallow (6)',
            'speed': 'Medium-Fast',
            'accuracy': 'Very High',
            'interpretability': 'Good'
        },
        {
            'name': 'LightGBM',
            'type': 'Boosting Ensemble',
            'trees': 'Sequential',
            'depth': 'Shallow (6)',
            'speed': 'Very Fast',
            'accuracy': 'Very High',
            'interpretability': 'Good'
        },
        {
            'name': 'SVM',
            'type': 'Kernel Method',
            'trees': 'N/A',
            'depth': 'N/A',
            'speed': 'Slow',
            'accuracy': 'Medium-High',
            'interpretability': 'Poor'
        }
    ]
    
    for idx, (ax, model) in enumerate(zip(axes.flat, models)):
        ax.axis('off')
        
        # Title box
        title_box = FancyBboxPatch(
            (0.1, 0.8), 0.8, 0.15,
            boxstyle="round,pad=0.02",
            facecolor='steelblue',
            edgecolor='black',
            transform=ax.transAxes
        )
        ax.add_patch(title_box)
        
        ax.text(0.5, 0.875, model['name'],
                ha='center', va='center', fontsize=16, fontweight='bold',
                color='white', transform=ax.transAxes)
        
        # Properties
        y_pos = 0.65
        properties = [
            ('Type', model['type']),
            ('Tree Structure', model['trees']),
            ('Tree Depth', model['depth']),
            ('Training Speed', model['speed']),
            ('Accuracy', model['accuracy']),
            ('Interpretability', model['interpretability'])
        ]
        
        for prop, value in properties:
            ax.text(0.15, y_pos, f"{prop}:", fontsize=11, fontweight='bold',
                   transform=ax.transAxes)
            ax.text(0.55, y_pos, value, fontsize=11,
                   transform=ax.transAxes)
            y_pos -= 0.1
    
    plt.tight_layout()
    plt.savefig('../outputs/reports/model_comparison_diagram.png', dpi=300, bbox_inches='tight')
    print("✅ Model comparison diagram saved to outputs/reports/model_comparison_diagram.png")
    plt.close()


def create_feature_engineering_diagram():
    """Create feature engineering process diagram."""
    
    fig, ax = plt.subplots(figsize=(14, 10))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis('off')
    
    ax.text(5, 9.5, 'Feature Engineering Process', 
            ha='center', fontsize=18, fontweight='bold')
    
    # Raw data
    raw_box = FancyBboxPatch(
        (0.5, 7.5), 2, 1.5,
        boxstyle="round,pad=0.1",
        facecolor='#ffcccc',
        edgecolor='black',
        linewidth=2
    )
    ax.add_patch(raw_box)
    ax.text(1.5, 8.5, 'RAW DATA', ha='center', fontsize=12, fontweight='bold')
    ax.text(1.5, 8.1, '• Coordinates', ha='center', fontsize=9)
    ax.text(1.5, 7.9, '• Elements', ha='center', fontsize=9)
    
    # Feature categories
    categories = [
        {'x': 3.5, 'y': 7.5, 'name': 'SPATIAL', 'features': ['Distance', 'Density', 'Proximity'], 'color': '#cce5ff'},
        {'x': 6, 'y': 7.5, 'name': 'GEOCHEMICAL', 'features': ['Concentrations', 'Ratios', 'Anomalies'], 'color': '#ccffcc'},
        {'x': 3.5, 'y': 5.5, 'name': 'TERRAIN', 'features': ['Elevation', 'Slope', 'Aspect'], 'color': '#ffffcc'},
        {'x': 6, 'y': 5.5, 'name': 'INTERACTIONS', 'features': ['Feature × Feature', 'Non-linear'], 'color': '#ffccff'}
    ]
    
    for cat in categories:
        box = FancyBboxPatch(
            (cat['x'], cat['y']), 2, 1.5,
            boxstyle="round,pad=0.1",
            facecolor=cat['color'],
            edgecolor='black',
            linewidth=2
        )
        ax.add_patch(box)
        
        ax.text(cat['x'] + 1, cat['y'] + 1.2, cat['name'], 
                ha='center', fontsize=11, fontweight='bold')
        
        y_offset = 0.9
        for feature in cat['features']:
            ax.text(cat['x'] + 1, cat['y'] + y_offset, f'• {feature}', 
                   ha='center', fontsize=8)
            y_offset -= 0.25
        
        # Arrow from raw data
        arrow = FancyArrowPatch(
            (2.5, 8), (cat['x'], cat['y'] + 0.75),
            arrowstyle='->,head_width=0.3,head_length=0.3',
            color='black',
            linewidth=1.5
        )
        ax.add_patch(arrow)
    
    # Final feature matrix
    final_box = FancyBboxPatch(
        (3, 2), 4, 2,
        boxstyle="round,pad=0.1",
        facecolor='#ccffee',
        edgecolor='black',
        linewidth=3
    )
    ax.add_patch(final_box)
    
    ax.text(5, 3.5, 'FEATURE MATRIX', ha='center', fontsize=14, fontweight='bold')
    ax.text(5, 3.1, '20-30 Features per Location', ha='center', fontsize=11)
    ax.text(5, 2.7, 'Ready for Model Training', ha='center', fontsize=10, style='italic')
    
    # Arrows to final box
    for cat in categories:
        arrow = FancyArrowPatch(
            (cat['x'] + 1, cat['y']), (5, 4),
            arrowstyle='->,head_width=0.3,head_length=0.3',
            color='black',
            linewidth=1.5
        )
        ax.add_patch(arrow)
    
    plt.tight_layout()
    plt.savefig('../outputs/reports/feature_engineering_diagram.png', dpi=300, bbox_inches='tight')
    print("✅ Feature engineering diagram saved to outputs/reports/feature_engineering_diagram.png")
    plt.close()


def create_training_flow_diagram():
    """Create training flow diagram showing SMOTE and model training."""
    
    fig, ax = plt.subplots(figsize=(12, 14))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 14)
    ax.axis('off')
    
    ax.text(5, 13.5, 'Training Flow with Class Imbalance Handling', 
            ha='center', fontsize=16, fontweight='bold')
    
    # Original data
    ax.text(5, 12.5, '1. Original Data (Imbalanced)', ha='center', fontsize=12, fontweight='bold')
    
    # Show class imbalance
    ax.barh([11.5], [95], left=[1], height=0.4, color='lightcoral', label='Negative (95%)')
    ax.barh([11.5], [5], left=[96], height=0.4, color='lightgreen', label='Positive (5%)')
    ax.text(5, 11.1, 'Highly Imbalanced!', ha='center', fontsize=10, style='italic', color='red')
    ax.legend(loc='upper right', bbox_to_anchor=(0.95, 0.95))
    
    # Arrow
    ax.arrow(5, 10.8, 0, -0.5, head_width=0.3, head_length=0.1, fc='black', ec='black')
    
    # SMOTE process
    smote_box = FancyBboxPatch(
        (2, 9), 6, 1.5,
        boxstyle="round,pad=0.1",
        facecolor='#ffe6cc',
        edgecolor='black',
        linewidth=2
    )
    ax.add_patch(smote_box)
    
    ax.text(5, 10.1, '2. SMOTE (Synthetic Minority Over-sampling)', 
            ha='center', fontsize=12, fontweight='bold')
    ax.text(5, 9.7, 'Generate synthetic positive samples', ha='center', fontsize=10)
    ax.text(5, 9.4, 'using k-nearest neighbors', ha='center', fontsize=10)
    
    # Arrow
    ax.arrow(5, 8.8, 0, -0.5, head_width=0.3, head_length=0.1, fc='black', ec='black')
    
    # Balanced data
    ax.text(5, 8, '3. Balanced Training Data', ha='center', fontsize=12, fontweight='bold')
    ax.barh([7.2], [50], left=[1], height=0.4, color='lightcoral', label='Negative (50%)')
    ax.barh([7.2], [50], left=[51], height=0.4, color='lightgreen', label='Positive (50%)')
    ax.text(5, 6.8, 'Balanced!', ha='center', fontsize=10, style='italic', color='green')
    
    # Arrow
    ax.arrow(5, 6.5, 0, -0.5, head_width=0.3, head_length=0.1, fc='black', ec='black')
    
    # Model training
    ax.text(5, 5.7, '4. Train Multiple Models', ha='center', fontsize=12, fontweight='bold')
    
    models_y = [4.8, 4.0, 3.2, 2.4]
    model_names = ['Random Forest', 'XGBoost', 'LightGBM', 'SVM']
    colors = ['#cce5ff', '#ccffcc', '#ffffcc', '#ffccff']
    
    for y, name, color in zip(models_y, model_names, colors):
        box = FancyBboxPatch(
            (2.5, y), 5, 0.6,
            boxstyle="round,pad=0.05",
            facecolor=color,
            edgecolor='black',
            linewidth=1.5
        )
        ax.add_patch(box)
        ax.text(5, y + 0.3, name, ha='center', va='center', fontsize=11)
    
    # Arrow
    ax.arrow(5, 2, 0, -0.5, head_width=0.3, head_length=0.1, fc='black', ec='black')
    
    # Evaluation
    eval_box = FancyBboxPatch(
        (2, 0.5), 6, 1,
        boxstyle="round,pad=0.1",
        facecolor='#e6ffe6',
        edgecolor='black',
        linewidth=2
    )
    ax.add_patch(eval_box)
    
    ax.text(5, 1.2, '5. Evaluate & Select Best Model', 
            ha='center', fontsize=12, fontweight='bold')
    ax.text(5, 0.8, 'Based on ROC-AUC, F1 Score, Cross-Validation', 
            ha='center', fontsize=9)
    
    plt.tight_layout()
    plt.savefig('../outputs/reports/training_flow_diagram.png', dpi=300, bbox_inches='tight')
    print("✅ Training flow diagram saved to outputs/reports/training_flow_diagram.png")
    plt.close()


if __name__ == '__main__':
    print("Creating architecture diagrams...")
    
    # Create output directory
    import os
    os.makedirs('../outputs/reports', exist_ok=True)
    
    create_pipeline_diagram()
    create_model_comparison_diagram()
    create_feature_engineering_diagram()
    create_training_flow_diagram()
    
    print("\n✅ All diagrams created successfully!")
    print("Check outputs/reports/ folder for visual diagrams")
