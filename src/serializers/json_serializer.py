"""
JSON Serializer Implementation

PROS:
- Human-readable (easy to debug)
- Universal support
- Built into Python

CONS:
- Large size (text-based)
- Slower than binary formats
- No native binary data support
"""

import json
import numpy as np
from typing import Any, Dict
from .base import Serializer


class NumpyEncoder(json.JSONEncoder):
    """Custom JSON encoder that handles numpy arrays."""
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()  # Convert numpy array to list
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        return super().default(obj)


class JSONSerializer(Serializer):
    """JSON-based serialization (text format)."""

    def serialize(self, data: Dict[str, Any]) -> bytes:
        """
        Convert dict to JSON string, then encode to bytes.

        Example: {"value": 42} -> b'{"value": 42}'

        Handles numpy arrays by converting them to lists.
        """
        json_str = json.dumps(data, cls=NumpyEncoder)
        return json_str.encode('utf-8')

    def deserialize(self, data: bytes) -> Dict[str, Any]:
        """
        Decode bytes to string, then parse JSON.

        Example: b'{"value": 42}' -> {"value": 42}
        """
        json_str = data.decode('utf-8')
        return json.loads(json_str)

    def get_name(self) -> str:
        return "JSON"
