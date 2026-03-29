"""
Data Generator for Anomaly Detection Testing

Supports both synthetic and real dataset loading:
1. SYNTHETIC: Generates traffic patterns with injected anomalies
2. REAL DATA: Loads from CSV files (for validation)

SYNTHETIC PATTERNS:
- Sine wave (cyclical traffic)
- Random walk (gradual changes)
- Constant with noise (stable baseline)
- Bursty (periodic spikes)

REAL DATASETS (optional):
- Can load any CSV with numeric columns
- Automatically detects and extracts numeric features
"""

import numpy as np
import random
import csv
from typing import List, Tuple, Optional
from enum import Enum
from pathlib import Path


class AnomalyType(Enum):
    """Types of anomalies to inject."""
    SPIKE = "spike"          # Sudden high value
    DROP = "drop"            # Sudden low value
    PLATEAU = "plateau"      # Sustained high value
    OSCILLATION = "oscillation"  # Rapid fluctuation


class DataGenerator:
    """Generate synthetic data or load real data for anomaly detection."""

    def __init__(self, seed: int = 42):
        """
        Initialize data generator.

        Args:
            seed: Random seed for reproducibility
        """
        random.seed(seed)
        np.random.seed(seed)

    def generate_normal_traffic(
        self,
        size: int = 1000,
        pattern: str = 'sine',
        noise_level: float = 0.1
    ) -> List[float]:
        """
        Generate normal traffic pattern.

        Args:
            size: Number of data points
            pattern: 'sine', 'random_walk', 'constant', or 'bursty'
            noise_level: Amount of random noise (0.0 - 1.0)

        Returns:
            List of values representing normal traffic
        """
        t = np.linspace(0, 10, size)

        if pattern == 'sine':
            # Cyclical pattern (like daily web traffic)
            data = 50 + 20 * np.sin(t) + 10 * np.sin(3 * t)

        elif pattern == 'random_walk':
            # Gradual changes (like CPU usage over time)
            steps = np.random.normal(0, 1, size)
            data = 50 + np.cumsum(steps) * 0.5

        elif pattern == 'constant':
            # Stable baseline (like steady network bandwidth)
            data = np.ones(size) * 50

        elif pattern == 'bursty':
            # Periodic spikes (like batch job execution)
            data = 30 + 10 * (np.sin(t * 2) ** 2)
            # Add occasional bursts
            for i in range(size):
                if random.random() < 0.05:  # 5% chance
                    data[i] += random.uniform(20, 40)

        else:
            data = np.ones(size) * 50

        # Add noise
        noise = np.random.normal(0, noise_level * 10, size)
        data = data + noise

        # Ensure non-negative
        data = np.maximum(data, 0)

        return data.tolist()

    def inject_anomalies(
        self,
        data: List[float],
        anomaly_ratio: float = 0.05,
        anomaly_types: List[AnomalyType] = None
    ) -> Tuple[List[float], List[int]]:
        """
        Inject anomalies into normal data.

        Args:
            data: Normal data
            anomaly_ratio: Proportion of points to make anomalous (0.0 - 1.0)
            anomaly_types: Types of anomalies to inject (default: all)

        Returns:
            Tuple of (data_with_anomalies, anomaly_indices)
        """
        if anomaly_types is None:
            anomaly_types = list(AnomalyType)

        data_with_anomalies = data.copy()
        anomaly_count = int(len(data) * anomaly_ratio)
        anomaly_indices = random.sample(range(len(data)), anomaly_count)

        baseline = np.mean(data)
        std = np.std(data)

        for idx in anomaly_indices:
            anomaly_type = random.choice(anomaly_types)

            if anomaly_type == AnomalyType.SPIKE:
                # Sudden high value (4-6 std above mean)
                data_with_anomalies[idx] = baseline + random.uniform(4, 6) * std

            elif anomaly_type == AnomalyType.DROP:
                # Sudden low value (near zero)
                data_with_anomalies[idx] = max(0, baseline - random.uniform(4, 6) * std)

            elif anomaly_type == AnomalyType.PLATEAU:
                # Sustained high value for 3-5 points
                duration = random.randint(3, 5)
                value = baseline + random.uniform(3, 5) * std
                for i in range(idx, min(idx + duration, len(data))):
                    data_with_anomalies[i] = value

            elif anomaly_type == AnomalyType.OSCILLATION:
                # Rapid fluctuation for 3-5 points
                duration = random.randint(3, 5)
                for i in range(idx, min(idx + duration, len(data))):
                    data_with_anomalies[i] = baseline + random.choice([-1, 1]) * random.uniform(3, 5) * std

        return data_with_anomalies, sorted(anomaly_indices)

    def generate_batch(
        self,
        batch_size: int = 100,
        pattern: str = 'sine',
        anomaly_ratio: float = 0.05
    ) -> Tuple[List[float], List[int]]:
        """
        Generate a batch of synthetic data with anomalies.

        Args:
            batch_size: Number of data points
            pattern: Traffic pattern type
            anomaly_ratio: Proportion of anomalies

        Returns:
            Tuple of (data, anomaly_indices)
        """
        normal_data = self.generate_normal_traffic(batch_size, pattern)
        return self.inject_anomalies(normal_data, anomaly_ratio)

    def generate_stream(
        self,
        total_points: int = 10000,
        chunk_size: int = 100,
        pattern: str = 'sine',
        anomaly_ratio: float = 0.05
    ):
        """
        Generate data in chunks (simulating streaming data).

        Args:
            total_points: Total data points to generate
            chunk_size: Size of each chunk
            pattern: Traffic pattern type
            anomaly_ratio: Proportion of anomalies

        Yields:
            Tuples of (chunk_data, chunk_anomaly_indices)
        """
        # Generate all data at once
        all_data, all_anomalies = self.generate_batch(total_points, pattern, anomaly_ratio)

        # Split into chunks
        for i in range(0, total_points, chunk_size):
            chunk_data = all_data[i:i+chunk_size]

            # Find anomalies in this chunk
            chunk_anomalies = [
                idx - i for idx in all_anomalies
                if i <= idx < i+chunk_size
            ]

            yield chunk_data, chunk_anomalies

    def load_csv(
        self,
        filepath: str,
        column: Optional[str] = None,
        max_rows: Optional[int] = None
    ) -> List[float]:
        """
        Load data from a CSV file.

        SUPPORTS REAL DATASETS for validation:
        - Network traffic logs
        - System metrics
        - Any numeric time series

        Args:
            filepath: Path to CSV file
            column: Column name to extract (if None, uses first numeric column)
            max_rows: Maximum rows to load (None = all)

        Returns:
            List of numeric values from the CSV

        Example:
            # Load network packet sizes
            data = gen.load_csv('network_traffic.csv', column='packet_size')
        """
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"CSV file not found: {filepath}")

        data = []

        with open(filepath, 'r') as f:
            reader = csv.DictReader(f)

            # If no column specified, find first numeric column
            if column is None:
                first_row = next(reader)
                for col_name, value in first_row.items():
                    try:
                        float(value)
                        column = col_name
                        data.append(float(value))
                        break
                    except (ValueError, TypeError):
                        continue

                if column is None:
                    raise ValueError("No numeric column found in CSV")

                print(f"Auto-selected column: '{column}'")

            # Read data
            for i, row in enumerate(reader):
                if max_rows and i >= max_rows:
                    break

                try:
                    value = float(row[column])
                    data.append(value)
                except (ValueError, TypeError, KeyError):
                    # Skip invalid rows
                    continue

        print(f"Loaded {len(data)} data points from {filepath}")
        return data

    def load_and_chunk(
        self,
        filepath: str,
        chunk_size: int = 100,
        column: Optional[str] = None,
        max_rows: Optional[int] = None
    ):
        """
        Load CSV and yield in chunks (for distributed processing).

        Args:
            filepath: Path to CSV file
            chunk_size: Size of each chunk
            column: Column name to extract
            max_rows: Maximum rows to load

        Yields:
            Chunks of data
        """
        all_data = self.load_csv(filepath, column, max_rows)

        # Split into chunks
        for i in range(0, len(all_data), chunk_size):
            yield all_data[i:i+chunk_size]


def demo_generator():
    """Demonstrate the data generator."""
    gen = DataGenerator()

    print("=" * 60)
    print("DATA GENERATOR DEMO")
    print("=" * 60)

    # Generate different patterns
    patterns = ['sine', 'random_walk', 'constant', 'bursty']

    for pattern in patterns:
        print(f"\n{pattern.upper()} PATTERN:")
        data, anomalies = gen.generate_batch(100, pattern=pattern, anomaly_ratio=0.1)

        print(f"  Generated: {len(data)} points")
        print(f"  Anomalies: {len(anomalies)} ({len(anomalies)/len(data)*100:.1f}%)")
        print(f"  Mean: {np.mean(data):.2f}")
        print(f"  Std Dev: {np.std(data):.2f}")
        print(f"  Min/Max: {min(data):.2f} / {max(data):.2f}")
        if anomalies:
            print(f"  First 5 anomaly indices: {anomalies[:5]}")

    # Demonstrate streaming
    print("\n\nSTREAMING DATA DEMO:")
    print("Generating 500 points in chunks of 100...")
    chunk_count = 0
    total_anomalies = 0
    for chunk, chunk_anomalies in gen.generate_stream(500, 100, pattern='sine', anomaly_ratio=0.05):
        chunk_count += 1
        total_anomalies += len(chunk_anomalies)
        print(f"  Chunk {chunk_count}: {len(chunk)} points, {len(chunk_anomalies)} anomalies")

    print(f"  Total chunks: {chunk_count}")
    print(f"  Total anomalies: {total_anomalies}")


if __name__ == '__main__':
    demo_generator()
