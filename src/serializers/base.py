"""
Base serializer interface for the distributed anomaly detection framework.

NETWORKING CONCEPT: Serialization Protocol Comparison
- Different formats have different size/speed trade-offs
- JSON: Human-readable but larger and slower
- MessagePack: Binary, smaller and faster than JSON
- Protobuf: Schema-based, most compact and efficient

This abstraction lets us swap serialization methods and benchmark them.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict


class Serializer(ABC):
    """Abstract base class for all serializers."""

    @abstractmethod
    def serialize(self, data: Dict[str, Any]) -> bytes:
        """
        Serialize a dictionary to bytes for network transmission.

        Args:
            data: Dictionary containing the data to serialize

        Returns:
            Serialized data as bytes (ready to send over socket)
        """
        pass

    @abstractmethod
    def deserialize(self, data: bytes) -> Dict[str, Any]:
        """
        Deserialize bytes back to a dictionary.

        Args:
            data: Serialized data as bytes (received from socket)

        Returns:
            Deserialized dictionary
        """
        pass

    @abstractmethod
    def get_name(self) -> str:
        """Return the name of this serialization format."""
        pass
