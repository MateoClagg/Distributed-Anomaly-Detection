"""
Z-Score Anomaly Detection

ALGORITHM: Statistical method based on standard deviation
- Calculate mean and standard deviation of data
- Points > 3 standard deviations from mean = anomaly

PROS:
- Simple and fast
- Works well for normally distributed data
- No training required

CONS:
- Assumes normal distribution
- Sensitive to outliers affecting mean/std
- Fixed threshold

USE CASE: Real-time detection with minimal computation
"""

import numpy as np
from typing import List, Tuple


class ZScoreDetector:
    """Detect anomalies using Z-score method."""

    def __init__(self, threshold: float = 3.0):
        """
        Initialize Z-score detector.

        Args:
            threshold: Number of standard deviations to consider anomalous
                      (default 3.0 = 99.7% confidence for normal distribution)
        """
        self.threshold = threshold
        self.name = "Z-Score"

    def detect(self, data) -> List[Tuple[int, float, bool]]:
        """
        Detect anomalies in a data stream.

        Args:
            data: List of numerical values OR numpy array of shape (n_samples, n_features)

        Returns:
            List of tuples: (index, value, is_anomaly)
        """
        # Convert to numpy array
        arr = np.array(data)

        # Handle 1D data (single feature)
        if arr.ndim == 1:
            if len(data) < 2:
                return [(i, val, False) for i, val in enumerate(data)]

            mean = np.mean(arr)
            std = np.std(arr)

            if std == 0:
                return [(i, val, False) for i, val in enumerate(data)]

            z_scores = np.abs((arr - mean) / std)

            results = []
            for i, (value, z_score) in enumerate(zip(data, z_scores)):
                is_anomaly = z_score > self.threshold
                results.append((i, value, is_anomaly))

            return results

        # Handle 2D data (multi-dimensional features)
        else:
            if arr.shape[0] < 2:
                return [(i, None, False) for i in range(arr.shape[0])]

            # Calculate per-feature statistics
            mean = np.mean(arr, axis=0)  # Mean for each feature
            std = np.std(arr, axis=0)    # Std for each feature

            # Avoid division by zero
            std[std == 0] = 1.0

            # Calculate Z-scores for each feature
            z_scores = np.abs((arr - mean) / std)

            # Aggregate: max Z-score across all features (most anomalous feature)
            max_z_scores = np.max(z_scores, axis=1)

            # Mark as anomaly if any feature exceeds threshold
            results = []
            for i, z_score in enumerate(max_z_scores):
                is_anomaly = z_score > self.threshold
                results.append((i, None, is_anomaly))  # None for multi-dim (no single value)

            return results

    def detect_single(self, value: float, window: List[float]) -> Tuple[bool, float]:
        """
        Detect if a single value is anomalous given a sliding window.

        Args:
            value: The value to check
            window: Historical data for calculating mean/std

        Returns:
            Tuple of (is_anomaly, z_score)
        """
        if len(window) < 2:
            return False, 0.0

        mean = np.mean(window)
        std = np.std(window)

        if std == 0:
            return False, 0.0

        z_score = abs((value - mean) / std)
        is_anomaly = z_score > self.threshold

        return is_anomaly, z_score
