"""
Model Training Module for Gold Prospectivity Prediction

Trains and evaluates machine learning models for predicting gold deposit locations.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import joblib
from datetime import datetime

# Machine Learning
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (classification_report, confusion_matrix, 
                            roc_auc_score, roc_curve, precision_recall_curve,
                            f1_score, accuracy_score)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline as ImbPipeline

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')


class GoldProspectivityModel:
    """
    Manages training and evaluation of gold prospectivity models.
    """
    
    def __init__(self, output_dir: str = '../models'):
        """
        Initialize the model trainer.
        
        Args:
            output_dir: Directory to save trained models
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.models = {}
        self.results = {}
        self.best_model = None
        self.best_model_name = None
    
    def prepare_data(self, 
                     X: pd.DataFrame,
                     y: pd.Series,
                     test_size: float = 0.2,
                     random_state: int = 42) -> tuple:
        """
        Prepare training and testing data.
        
        Args:
            X: Feature matrix
            y: Target variable
            test_size: Proportion of data for testing
            random_state: Random seed
            
        Returns:
            X_train, X_test, y_train, y_test
        """
        print("Preparing data...")
        print(f"Total samples: {len(X)}")
        print(f"Positive samples: {y.sum()} ({y.sum()/len(y)*100:.1f}%)")
        print(f"Negative samples: {len(y)-y.sum()} ({(len(y)-y.sum())/len(y)*100:.1f}%)")
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        print(f"\nTraining set: {len(X_train)} samples")
        print(f"Testing set: {len(X_test)} samples")
        
        return X_train, X_test, y_train, y_test
    
    def handle_class_imbalance(self,
                               X_train: pd.DataFrame,
                               y_train: pd.Series,
                               method: str = 'smote') -> tuple:
        """
        Handle class imbalance using oversampling/undersampling.
        
        Args:
            X_train: Training features
            y_train: Training labels
            method: Method to use ('smote', 'undersample', 'both')
            
        Returns:
            Resampled X_train, y_train
        """
        print(f"\nHandling class imbalance using {method}...")
        print(f"Original class distribution: {np.bincount(y_train)}")
        
        if method == 'smote':
            sampler = SMOTE(random_state=42)
            X_resampled, y_resampled = sampler.fit_resample(X_train, y_train)
        
        elif method == 'undersample':
            sampler = RandomUnderSampler(random_state=42)
            X_resampled, y_resampled = sampler.fit_resample(X_train, y_train)
        
        elif method == 'both':
            # Combine SMOTE and undersampling
            over = SMOTE(sampling_strategy=0.5, random_state=42)
            under = RandomUnderSampler(sampling_strategy=0.8, random_state=42)
            pipeline = ImbPipeline([('over', over), ('under', under)])
            X_resampled, y_resampled = pipeline.fit_resample(X_train, y_train)
        
        else:
            X_resampled, y_resampled = X_train, y_train
        
        print(f"Resampled class distribution: {np.bincount(y_resampled)}")
        
        return X_resampled, y_resampled
    
    def train_random_forest(self, X_train, y_train, **kwargs):
        """Train Random Forest model."""
        print("\n" + "="*60)
        print("Training Random Forest Classifier")
        print("="*60)
        
        params = {
            'n_estimators': kwargs.get('n_estimators', 200),
            'max_depth': kwargs.get('max_depth', 20),
            'min_samples_split': kwargs.get('min_samples_split', 5),
            'min_samples_leaf': kwargs.get('min_samples_leaf', 2),
            'class_weight': kwargs.get('class_weight', 'balanced'),
            'random_state': kwargs.get('random_state', 42),
            'n_jobs': -1
        }
        
        model = RandomForestClassifier(**params)
        model.fit(X_train, y_train)
        
        self.models['RandomForest'] = model
        print("Random Forest training complete!")
        
        return model
    
    def train_xgboost(self, X_train, y_train, **kwargs):
        """Train XGBoost model."""
        print("\n" + "="*60)
        print("Training XGBoost Classifier")
        print("="*60)
        
        # Calculate scale_pos_weight for imbalanced data
        scale_pos_weight = len(y_train[y_train == 0]) / len(y_train[y_train == 1])
        
        params = {
            'n_estimators': kwargs.get('n_estimators', 200),
            'max_depth': kwargs.get('max_depth', 6),
            'learning_rate': kwargs.get('learning_rate', 0.1),
            'scale_pos_weight': scale_pos_weight,
            'random_state': kwargs.get('random_state', 42),
            'n_jobs': -1
        }
        
        model = XGBClassifier(**params)
        model.fit(X_train, y_train)
        
        self.models['XGBoost'] = model
        print("XGBoost training complete!")
        
        return model
    
    def train_lightgbm(self, X_train, y_train, **kwargs):
        """Train LightGBM model."""
        print("\n" + "="*60)
        print("Training LightGBM Classifier")
        print("="*60)
        
        params = {
            'n_estimators': kwargs.get('n_estimators', 200),
            'max_depth': kwargs.get('max_depth', 6),
            'learning_rate': kwargs.get('learning_rate', 0.1),
            'class_weight': kwargs.get('class_weight', 'balanced'),
            'random_state': kwargs.get('random_state', 42),
            'n_jobs': -1
        }
        
        model = LGBMClassifier(**params)
        model.fit(X_train, y_train)
        
        self.models['LightGBM'] = model
        print("LightGBM training complete!")
        
        return model
    
    def train_svm(self, X_train, y_train, **kwargs):
        """Train SVM model."""
        print("\n" + "="*60)
        print("Training SVM Classifier")
        print("="*60)
        
        params = {
            'C': kwargs.get('C', 1.0),
            'kernel': kwargs.get('kernel', 'rbf'),
            'class_weight': kwargs.get('class_weight', 'balanced'),
            'probability': True,
            'random_state': kwargs.get('random_state', 42)
        }
        
        model = SVC(**params)
        model.fit(X_train, y_train)
        
        self.models['SVM'] = model
        print("SVM training complete!")
        
        return model
    
    def evaluate_model(self, 
                      model,
                      model_name: str,
                      X_test,
                      y_test) -> dict:
        """
        Evaluate model performance.
        
        Args:
            model: Trained model
            model_name: Name of the model
            X_test: Test features
            y_test: Test labels
            
        Returns:
            Dictionary of evaluation metrics
        """
        print(f"\nEvaluating {model_name}...")
        
        # Predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Metrics
        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        
        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        
        results = {
            'model_name': model_name,
            'accuracy': accuracy,
            'f1_score': f1,
            'roc_auc': roc_auc,
            'confusion_matrix': cm,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba,
            'classification_report': classification_report(y_test, y_pred)
        }
        
        self.results[model_name] = results
        
        print(f"\nResults for {model_name}:")
        print(f"  Accuracy: {accuracy:.4f}")
        print(f"  F1 Score: {f1:.4f}")
        print(f"  ROC-AUC: {roc_auc:.4f}")
        print(f"\nConfusion Matrix:")
        print(cm)
        print(f"\nClassification Report:")
        print(results['classification_report'])
        
        return results
    
    def plot_roc_curves(self, X_test, y_test, save_path: str = None):
        """Plot ROC curves for all models."""
        plt.figure(figsize=(10, 8))
        
        for model_name, model in self.models.items():
            y_pred_proba = model.predict_proba(X_test)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
            auc = roc_auc_score(y_test, y_pred_proba)
            
            plt.plot(fpr, tpr, label=f'{model_name} (AUC = {auc:.3f})', linewidth=2)
        
        plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('ROC Curves - Model Comparison', fontsize=16, fontweight='bold')
        plt.legend(loc='lower right', fontsize=10)
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"\nROC curves saved to {save_path}")
        
        plt.show()
    
    def plot_feature_importance(self, 
                               model,
                               feature_names: list,
                               model_name: str,
                               top_n: int = 20,
                               save_path: str = None):
        """Plot feature importance."""
        if not hasattr(model, 'feature_importances_'):
            print(f"Model {model_name} does not have feature_importances_ attribute")
            return
        
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1][:top_n]
        
        plt.figure(figsize=(12, 8))
        plt.barh(range(top_n), importances[indices], align='center')
        plt.yticks(range(top_n), [feature_names[i] for i in indices])
        plt.xlabel('Feature Importance', fontsize=12)
        plt.title(f'Top {top_n} Feature Importances - {model_name}', 
                 fontsize=16, fontweight='bold')
        plt.gca().invert_yaxis()
        plt.grid(True, alpha=0.3, axis='x')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Feature importance plot saved to {save_path}")
        
        plt.show()
    
    def compare_models(self, save_path: str = None):
        """Compare all trained models."""
        if not self.results:
            print("No models have been evaluated yet.")
            return
        
        comparison_df = pd.DataFrame({
            'Model': list(self.results.keys()),
            'Accuracy': [self.results[m]['accuracy'] for m in self.results.keys()],
            'F1 Score': [self.results[m]['f1_score'] for m in self.results.keys()],
            'ROC-AUC': [self.results[m]['roc_auc'] for m in self.results.keys()]
        })
        
        print("\n" + "="*60)
        print("MODEL COMPARISON")
        print("="*60)
        print(comparison_df.to_string(index=False))
        print("="*60)
        
        # Determine best model based on ROC-AUC
        best_idx = comparison_df['ROC-AUC'].idxmax()
        self.best_model_name = comparison_df.loc[best_idx, 'Model']
        self.best_model = self.models[self.best_model_name]
        
        print(f"\nBest model: {self.best_model_name} (ROC-AUC: {comparison_df.loc[best_idx, 'ROC-AUC']:.4f})")
        
        # Plot comparison
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        metrics = ['Accuracy', 'F1 Score', 'ROC-AUC']
        
        for idx, (ax, metric) in enumerate(zip(axes, metrics)):
            ax.bar(comparison_df['Model'], comparison_df[metric], color='steelblue', edgecolor='black')
            ax.set_ylabel(metric, fontsize=12)
            ax.set_title(metric, fontsize=14, fontweight='bold')
            ax.set_ylim([0, 1])
            ax.grid(True, alpha=0.3, axis='y')
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Comparison plot saved to {save_path}")
        
        plt.show()
        
        return comparison_df
    
    def save_model(self, model_name: str = None):
        """Save trained model to disk."""
        if model_name is None:
            model_name = self.best_model_name
            model = self.best_model
        else:
            model = self.models.get(model_name)
        
        if model is None:
            print(f"Model {model_name} not found.")
            return
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{model_name}_{timestamp}.pkl"
        filepath = self.output_dir / filename
        
        joblib.dump(model, filepath)
        print(f"\nModel saved to {filepath}")
        
        return filepath
    
    def load_model(self, filepath: str):
        """Load a trained model from disk."""
        model = joblib.load(filepath)
        print(f"Model loaded from {filepath}")
        return model


if __name__ == '__main__':
    print("Model training module ready!")
    print("\nExample usage:")
    print("  trainer = GoldProspectivityModel()")
    print("  trainer.train_random_forest(X_train, y_train)")
    print("  trainer.evaluate_model(model, 'RandomForest', X_test, y_test)")
