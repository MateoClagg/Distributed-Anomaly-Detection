"""
Serialization module for distributed anomaly detection.

Uses JSON for human-readable, universal data serialization over TCP.
"""

from .base import Serializer
from .json_serializer import JSONSerializer

__all__ = [
    'Serializer',
    'JSONSerializer',
]
