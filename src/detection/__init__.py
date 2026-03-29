"""
Anomaly detection algorithms module.

Provides multiple detection methods for comparison:
- Z-Score: Fast statistical method
- IQR: Robust to outliers
- Isolation Forest: ML-based for complex patterns
"""

from .zscore import ZScoreDetector
from .iqr import IQRDetector
from .isolation_forest import IsolationForestDetector

__all__ = [
    'ZScoreDetector',
    'IQRDetector',
    'IsolationForestDetector',
]
