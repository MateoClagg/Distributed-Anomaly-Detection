"""
Isolation Forest Anomaly Detection

ALGORITHM: Machine Learning approach
- Builds random decision trees
- Anomalies are isolated faster (fewer splits needed)
- Assigns anomaly score based on path length

PROS:
- Handles multi-dimensional data
- No distribution assumptions
- Good for complex patterns
- Detects local and global anomalies

CONS:
- Requires training data
- Slower than statistical methods
- More memory intensive
- Black box (less interpretable)
- Requires setting contamination parameter

CONTAMINATION PARAMETER:
The contamination parameter tells the model what % of data is expected to be anomalous.

FOR LABELED DATA (like UNSW-NB15):
- Set contamination = actual attack ratio from dataset
- Example: If 13% attacks, use contamination=0.13

FOR REAL-WORLD UNLABELED DATA:
1. Historical Baseline: Analyze known-good period, estimate contamination
2. Conservative Default: Use 0.01-0.05 (assume 95-99% normal traffic)
3. Adaptive Mode: Start conservative, adjust based on detection rates
4. Domain Knowledge: Security experts estimate expected attack rate

USE CASE: Complex patterns, multi-variate data
"""

from sklearn.ensemble import IsolationForest as SKLearnIF
import numpy as np
from typing import List, Tuple, Optional


class IsolationForestDetector:
    """Detect anomalies using Isolation Forest (ML-based)."""

    def __init__(self, contamination: float = 0.1, random_state: int = 42, adaptive: bool = False):
        """
        Initialize Isolation Forest detector.

        Args:
            contamination: Expected proportion of anomalies (default 0.1 = 10%)
                          - For labeled data: set to actual attack ratio
                          - For unlabeled data: use conservative default (0.01-0.05)
            random_state: Random seed for reproducibility
            adaptive: If True, use 'auto' contamination (sklearn decides based on data)
        """
        self.contamination = contamination
        self.adaptive = adaptive

        if adaptive:
            # Let sklearn auto-determine contamination threshold
            self.model = SKLearnIF(
                contamination='auto',
                random_state=random_state,
                n_estimators=100
            )
        else:
            self.model = SKLearnIF(
                contamination=contamination,
                random_state=random_state,
                n_estimators=100
            )
        self.name = "Isolation Forest"
        self.is_fitted = False

    def train(self, data) -> None:
        """
        Train the model on historical data.

        Args:
            data: Training data - List[float] or numpy array of shape (n_samples, n_features)
        """
        X = np.array(data)

        # Handle 1D data: reshape to 2D
        if X.ndim == 1:
            X = X.reshape(-1, 1)

        self.model.fit(X)
        self.is_fitted = True

    def detect(self, data) -> List[Tuple[int, float, bool]]:
        """
        Detect anomalies in data.

        Args:
            data: List of numerical values OR numpy array of shape (n_samples, n_features)

        Returns:
            List of tuples: (index, value, is_anomaly)
        """
        X = np.array(data)

        # Handle 1D data: reshape to 2D
        if X.ndim == 1:
            if not self.is_fitted:
                self.train(data)
            X = X.reshape(-1, 1)

            predictions = self.model.predict(X)
            scores = self.model.score_samples(X)

            results = []
            for i, (value, pred, score) in enumerate(zip(data, predictions, scores)):
                is_anomaly = (pred == -1)
                results.append((i, value, is_anomaly))

            return results

        # Handle 2D data (multi-dimensional)
        else:
            if not self.is_fitted:
                self.train(data)

            # Predict: -1 = anomaly, 1 = normal
            predictions = self.model.predict(X)

            # Get anomaly scores (more negative = more anomalous)
            scores = self.model.score_samples(X)

            results = []
            for i, (pred, score) in enumerate(zip(predictions, scores)):
                is_anomaly = (pred == -1)
                results.append((i, None, is_anomaly))  # None for multi-dim

            return results

    def detect_single(self, value: float, window: Optional[List[float]] = None) -> Tuple[bool, float]:
        """
        Detect if a single value is anomalous.

        Args:
            value: The value to check
            window: Optional training data (if not already fitted)

        Returns:
            Tuple of (is_anomaly, anomaly_score)
        """
        if not self.is_fitted and window:
            self.train(window)

        if not self.is_fitted:
            return False, 0.0

        X = np.array([[value]])
        prediction = self.model.predict(X)[0]
        score = self.model.score_samples(X)[0]

        is_anomaly = (prediction == -1)
        return is_anomaly, abs(score)
