"""
Gold Prospectivity Prediction Package

A machine learning framework for mineral prospectivity mapping.
"""

__version__ = '1.0.0'
__author__ = 'Gold Prospectivity Team'

from .data_processing import DataProcessor
from .feature_engineering import FeatureEngineer
from .model_training import GoldProspectivityModel
from .prediction import ProspectivityMapper

__all__ = [
    'DataProcessor',
    'FeatureEngineer',
    'GoldProspectivityModel',
    'ProspectivityMapper'
]
