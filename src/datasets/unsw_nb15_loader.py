"""
UNSW-NB15 Dataset Loader

The UNSW-NB15 dataset contains real network traffic with 49 features including:
- Network flow features (duration, protocol, service, state)
- Packet statistics (packets, bytes, TTL)
- Timing features (inter-arrival times, jitter, RTT)
- Content features (HTTP methods, FTP commands)
- Label: 0 (normal) or 1 (attack)
- Attack categories: Exploits, DoS, Generic, Fuzzers, Analysis, etc.

This loader:
1. Loads and preprocesses the UNSW-NB15 dataset
2. Handles categorical encoding (protocol, service, state)
3. Normalizes numerical features
4. Provides streaming interface compatible with the distributed system
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Iterator, Tuple, List, Optional
from sklearn.preprocessing import LabelEncoder, StandardScaler
import logging

logger = logging.getLogger(__name__)


class UNSWNS15Loader:
    """Load and preprocess UNSW-NB15 network traffic dataset."""

    # Features to use (excluding non-numeric and target columns)
    # Note: Column names match NUSW-NB15_features.csv (case-sensitive)
    FEATURE_COLUMNS = [
        'dur', 'sbytes', 'dbytes', 'sttl', 'dttl', 'sloss', 'dloss',
        'Sload', 'Dload', 'Spkts', 'Dpkts', 'swin', 'dwin', 'stcpb',
        'dtcpb', 'smeansz', 'dmeansz', 'trans_depth', 'res_bdy_len',
        'Sjit', 'Djit', 'Sintpkt', 'Dintpkt', 'tcprtt', 'synack', 'ackdat',
        'is_sm_ips_ports', 'ct_state_ttl', 'ct_flw_http_mthd', 'is_ftp_login',
        'ct_ftp_cmd', 'ct_srv_src', 'ct_srv_dst', 'ct_dst_ltm', 'ct_src_ltm',
        'ct_src_dport_ltm', 'ct_dst_sport_ltm', 'ct_dst_src_ltm'
    ]

    # Categorical columns to encode
    CATEGORICAL_COLUMNS = ['proto', 'service', 'state']

    def __init__(self, data_dir: str = 'data'):
        """
        Initialize loader.

        Args:
            data_dir: Directory containing UNSW-NB15 CSV files
        """
        self.data_dir = Path(data_dir)
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.data = None
        self.labels = None
        self.feature_names = None

    def load_dataset(
        self,
        dataset_type: str = 'training',
        sample_size: Optional[int] = None,
        balance_classes: bool = True
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load UNSW-NB15 dataset.

        Args:
            dataset_type: 'training', 'testing', or 'full' (all CSV files)
            sample_size: Number of samples to load (None = all)
            balance_classes: Whether to balance normal/attack samples

        Returns:
            (features, labels) - features is (n_samples, n_features), labels is (n_samples,)
        """
        logger.info(f"Loading UNSW-NB15 {dataset_type} dataset...")

        # Determine which file(s) to load
        if dataset_type == 'training':
            file_path = self.data_dir / 'UNSW_NB15_training-set.csv'
            df = pd.read_csv(file_path)
        elif dataset_type == 'testing':
            file_path = self.data_dir / 'UNSW_NB15_testing-set.csv'
            df = pd.read_csv(file_path)
        elif dataset_type == 'full':
            # Load all raw data files
            dfs = []
            for i in range(1, 5):  # UNSW-NB15_1.csv to UNSW-NB15_4.csv
                file_path = self.data_dir / f'UNSW-NB15_{i}.csv'
                if file_path.exists():
                    logger.info(f"Loading {file_path.name}...")
                    dfs.append(pd.read_csv(file_path))
            df = pd.concat(dfs, ignore_index=True)
        elif dataset_type.startswith('UNSW-NB15_'):
            # Load specific raw file (e.g., 'UNSW-NB15_1')
            # These files have NO headers, so we need to add them
            file_path = self.data_dir / f'{dataset_type}.csv'
            logger.info(f"Loading {file_path.name} (~700k records)...")

            # Column names from NUSW-NB15_features.csv
            column_names = [
                'srcip', 'sport', 'dstip', 'dsport', 'proto', 'state', 'dur', 'sbytes',
                'dbytes', 'sttl', 'dttl', 'sloss', 'dloss', 'service', 'Sload', 'Dload',
                'Spkts', 'Dpkts', 'swin', 'dwin', 'stcpb', 'dtcpb', 'smeansz', 'dmeansz',
                'trans_depth', 'res_bdy_len', 'Sjit', 'Djit', 'Stime', 'Ltime', 'Sintpkt',
                'Dintpkt', 'tcprtt', 'synack', 'ackdat', 'is_sm_ips_ports', 'ct_state_ttl',
                'ct_flw_http_mthd', 'is_ftp_login', 'ct_ftp_cmd', 'ct_srv_src', 'ct_srv_dst',
                'ct_dst_ltm', 'ct_src_ltm', 'ct_src_dport_ltm', 'ct_dst_sport_ltm',
                'ct_dst_src_ltm', 'attack_cat', 'Label'
            ]

            df = pd.read_csv(file_path, names=column_names, header=None)
        else:
            raise ValueError(f"Unknown dataset_type: {dataset_type}")

        logger.info(f"Loaded {len(df)} records")

        # Sample if requested
        if sample_size and sample_size < len(df):
            df = df.sample(n=sample_size, random_state=42)
            logger.info(f"Sampled down to {len(df)} records")

        # Balance classes if requested
        if balance_classes and 'label' in df.columns:
            normal = df[df['label'] == 0]
            attack = df[df['label'] == 1]
            min_count = min(len(normal), len(attack))

            logger.info(f"Original: {len(normal)} normal, {len(attack)} attack")
            logger.info(f"Balancing to {min_count} samples per class...")

            normal = normal.sample(n=min_count, random_state=42)
            attack = attack.sample(n=min_count, random_state=42)
            df = pd.concat([normal, attack], ignore_index=True).sample(frac=1, random_state=42)

            logger.info(f"Balanced dataset: {len(df)} total records")

        # Preprocess
        features, labels = self._preprocess(df)

        self.data = features
        self.labels = labels

        logger.info(f"Dataset ready: {features.shape[0]} samples, {features.shape[1]} features")
        logger.info(f"Attack ratio: {np.mean(labels):.2%}")

        return features, labels

    def _preprocess(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Preprocess dataset: encode categoricals, normalize, handle missing values.

        Args:
            df: Raw dataframe

        Returns:
            (features, labels)
        """
        # Extract labels (if available)
        # Raw files use 'Label' (capital), processed files use 'label' (lowercase)
        if 'Label' in df.columns:
            labels = df['Label'].values
        elif 'label' in df.columns:
            labels = df['label'].values
        else:
            labels = None

        # Encode categorical columns
        for col in self.CATEGORICAL_COLUMNS:
            if col in df.columns:
                if col not in self.label_encoders:
                    self.label_encoders[col] = LabelEncoder()
                    df[col] = self.label_encoders[col].fit_transform(df[col].astype(str))
                else:
                    # Handle unseen categories
                    le = self.label_encoders[col]
                    df[col] = df[col].apply(lambda x: x if x in le.classes_ else 'unknown')
                    df[col] = le.transform(df[col].astype(str))

        # Build feature list (numeric + encoded categoricals)
        feature_cols = self.CATEGORICAL_COLUMNS + self.FEATURE_COLUMNS
        available_cols = [col for col in feature_cols if col in df.columns]

        self.feature_names = available_cols

        # Extract features
        features = df[available_cols].values

        # Handle missing values (replace with median)
        features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

        # Normalize features
        features = self.scaler.fit_transform(features)

        return features, labels

    def generate_stream(
        self,
        chunk_size: int = 500,
        total_samples: Optional[int] = None,
        shuffle: bool = True
    ) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        """
        Generate data stream compatible with demo system.

        Args:
            chunk_size: Number of samples per chunk
            total_samples: Total samples to stream (None = all)
            shuffle: Whether to shuffle data

        Yields:
            (chunk_data, chunk_labels) - chunk_data is (chunk_size, n_features)
        """
        if self.data is None:
            raise ValueError("Dataset not loaded. Call load_dataset() first.")

        data = self.data
        labels = self.labels

        # Limit total samples
        if total_samples and total_samples < len(data):
            indices = np.random.choice(len(data), total_samples, replace=False) if shuffle else np.arange(total_samples)
            data = data[indices]
            labels = labels[indices]

        # Shuffle
        if shuffle:
            perm = np.random.permutation(len(data))
            data = data[perm]
            labels = labels[perm]

        # Stream in chunks
        for i in range(0, len(data), chunk_size):
            chunk_data = data[i:i + chunk_size]
            chunk_labels = labels[i:i + chunk_size]

            # Expected anomalies = actual attack labels in chunk
            expected_anomalies = np.sum(chunk_labels)

            yield chunk_data, expected_anomalies

    def get_feature_names(self) -> List[str]:
        """Get list of feature names."""
        return self.feature_names if self.feature_names else []

    def get_stats(self) -> dict:
        """Get dataset statistics."""
        if self.data is None or self.labels is None:
            return {}

        return {
            'total_samples': len(self.data),
            'num_features': self.data.shape[1],
            'num_attacks': int(np.sum(self.labels)),
            'num_normal': int(len(self.labels) - np.sum(self.labels)),
            'attack_ratio': float(np.mean(self.labels)),
            'feature_names': self.get_feature_names()
        }


if __name__ == '__main__':
    """Test the loader."""
    logging.basicConfig(level=logging.INFO)

    loader = UNSWNS15Loader(data_dir='../../data')

    # Load training set
    features, labels = loader.load_dataset('training', sample_size=5000, balance_classes=True)

    print(f"\nDataset loaded:")
    print(f"  Shape: {features.shape}")
    print(f"  Features: {loader.get_feature_names()[:10]}... (showing first 10)")
    print(f"  Attack ratio: {np.mean(labels):.2%}")
    print(f"\nStats: {loader.get_stats()}")

    # Test streaming
    print(f"\nTesting stream (first 2 chunks):")
    for i, (chunk, expected) in enumerate(loader.generate_stream(chunk_size=500)):
        print(f"  Chunk {i+1}: shape={chunk.shape}, expected_anomalies={expected}")
        if i >= 1:
            break
