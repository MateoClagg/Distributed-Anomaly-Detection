"""
IQR (Interquartile Range) Anomaly Detection

ALGORITHM: Based on quartiles (percentiles)
- Calculate Q1 (25th percentile) and Q3 (75th percentile)
- IQR = Q3 - Q1
- Anomaly if value < Q1 - 1.5*IQR or value > Q3 + 1.5*IQR

PROS:
- Robust to outliers (doesn't use mean)
- Works with non-normal distributions
- Standard method (used in box plots)

CONS:
- Less sensitive than Z-score
- Requires sorting data (slower)
- Fixed multiplier (1.5)

USE CASE: Data with unknown distribution or outliers
"""

import numpy as np
from typing import List, Tuple


class IQRDetector:
    """Detect anomalies using Interquartile Range method."""

    def __init__(self, multiplier: float = 1.5):
        """
        Initialize IQR detector.

        Args:
            multiplier: IQR multiplier for bounds (default 1.5 = standard)
                       Tukey's fences: 1.5 for outliers, 3.0 for extreme outliers
        """
        self.multiplier = multiplier
        self.name = "IQR"

    def detect(self, data) -> List[Tuple[int, float, bool]]:
        """
        Detect anomalies using IQR method.

        Args:
            data: List of numerical values OR numpy array of shape (n_samples, n_features)

        Returns:
            List of tuples: (index, value, is_anomaly)
        """
        arr = np.array(data)

        # Handle 1D data (single feature)
        if arr.ndim == 1:
            if len(data) < 4:
                return [(i, val, False) for i, val in enumerate(data)]

            q1 = np.percentile(arr, 25)
            q3 = np.percentile(arr, 75)
            iqr = q3 - q1

            lower_bound = q1 - self.multiplier * iqr
            upper_bound = q3 + self.multiplier * iqr

            results = []
            for i, value in enumerate(data):
                is_anomaly = value < lower_bound or value > upper_bound
                results.append((i, value, is_anomaly))

            return results

        # Handle 2D data (multi-dimensional features)
        else:
            if arr.shape[0] < 4:
                return [(i, None, False) for i in range(arr.shape[0])]

            # Calculate per-feature quartiles
            q1 = np.percentile(arr, 25, axis=0)  # Q1 for each feature
            q3 = np.percentile(arr, 75, axis=0)  # Q3 for each feature
            iqr = q3 - q1

            # Calculate bounds for each feature
            lower_bounds = q1 - self.multiplier * iqr
            upper_bounds = q3 + self.multiplier * iqr

            # Check if any feature is anomalous
            below_lower = arr < lower_bounds
            above_upper = arr > upper_bounds
            is_anomalous = np.any(below_lower | above_upper, axis=1)

            results = []
            for i, is_anom in enumerate(is_anomalous):
                results.append((i, None, bool(is_anom)))

            return results

    def detect_single(self, value: float, window: List[float]) -> Tuple[bool, float]:
        """
        Detect if a single value is anomalous given a sliding window.

        Args:
            value: The value to check
            window: Historical data for calculating IQR

        Returns:
            Tuple of (is_anomaly, distance_from_bound)
        """
        if len(window) < 4:
            return False, 0.0

        arr = np.array(window)
        q1 = np.percentile(arr, 25)
        q3 = np.percentile(arr, 75)
        iqr = q3 - q1

        lower_bound = q1 - self.multiplier * iqr
        upper_bound = q3 + self.multiplier * iqr

        # Calculate distance from nearest bound
        if value < lower_bound:
            distance = lower_bound - value
            is_anomaly = True
        elif value > upper_bound:
            distance = value - upper_bound
            is_anomaly = True
        else:
            distance = 0.0
            is_anomaly = False

        return is_anomaly, distance
