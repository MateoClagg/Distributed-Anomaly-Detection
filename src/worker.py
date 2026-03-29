"""
Worker Node for Distributed Anomaly Detection

NETWORKING CONCEPTS DEMONSTRATED:
1. TCP client-server communication
2. Message framing (length-prefix protocol)
3. Request-response pattern
4. Connection management and reconnection
5. Serialization/deserialization over network

ARCHITECTURE:
- Workers connect to master node
- Receive data chunks to process
- Run anomaly detection locally
- Send results back to master
- Report resource usage metrics
"""

import asyncio
import time
import psutil
import logging
from typing import Dict, Any, Optional
from src.serializers import Serializer, JSONSerializer
from src.detection.zscore import ZScoreDetector
from src.detection.iqr import IQRDetector
from src.detection.isolation_forest import IsolationForestDetector

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class WorkerNode:
    """Worker node that processes anomaly detection tasks."""

    def __init__(
        self,
        worker_id: str,
        master_host: str = '127.0.0.1',
        master_port: int = 8001,
        serializer: Optional[Serializer] = None,
        detector_type: str = 'zscore',
        contamination: float = 0.1
    ):
        """
        Initialize worker node.

        Args:
            worker_id: Unique identifier for this worker
            master_host: Master node IP address
            master_port: Master node port
            serializer: Serialization format (default JSON)
            detector_type: 'zscore', 'iqr', or 'isolation_forest'
            contamination: Expected anomaly ratio for Isolation Forest (default 0.1)
        """
        self.worker_id = worker_id
        self.master_host = master_host
        self.master_port = master_port
        self.serializer = serializer or JSONSerializer()
        self.contamination = contamination

        # Initialize detector
        self.detector = self._init_detector(detector_type)
        self.detector_type = detector_type

        # Connection state
        self.reader: Optional[asyncio.StreamReader] = None
        self.writer: Optional[asyncio.StreamWriter] = None
        self.is_connected = False

        # Statistics
        self.tasks_processed = 0
        self.total_processing_time = 0.0

    def _init_detector(self, detector_type: str):
        """Initialize the appropriate anomaly detector."""
        detectors = {
            'zscore': ZScoreDetector(),
            'iqr': IQRDetector(),
            'isolation_forest': IsolationForestDetector(contamination=self.contamination)
        }
        return detectors.get(detector_type, ZScoreDetector())

    async def connect(self) -> bool:
        """
        Connect to master node.

        NETWORKING CONCEPT: TCP connection establishment (3-way handshake)
        """
        try:
            logger.info(f"[Worker {self.worker_id}] Connecting to master at {self.master_host}:{self.master_port}")
            self.reader, self.writer = await asyncio.open_connection(
                self.master_host,
                self.master_port
            )
            self.is_connected = True

            # Send registration message
            await self._send_message({
                'type': 'register',
                'worker_id': self.worker_id,
                'detector': self.detector_type,
                'serializer': self.serializer.get_name()
            })

            logger.info(f"[Worker {self.worker_id}] Connected and registered")
            return True

        except ConnectionRefusedError:
            logger.error(f"[Worker {self.worker_id}] Could not connect to master. Is it running?")
            return False
        except Exception as e:
            logger.error(f"[Worker {self.worker_id}] Connection error: {e}")
            return False

    async def _send_message(self, message: Dict[str, Any]) -> None:
        """
        Send a message to master using length-prefix framing.

        NETWORKING CONCEPT: Message Framing
        - Problem: TCP is a stream protocol, messages can be split/merged
        - Solution: Send length first, then message
        - Format: [4 bytes length][message bytes]
        """
        if not self.writer:
            return

        # Serialize message
        message_bytes = self.serializer.serialize(message)

        # Create length prefix (4 bytes, big-endian)
        length = len(message_bytes)
        length_prefix = length.to_bytes(4, byteorder='big')

        # Send: [length][message]
        self.writer.write(length_prefix + message_bytes)
        await self.writer.drain()

    async def _receive_message(self) -> Optional[Dict[str, Any]]:
        """
        Receive a length-prefixed message.

        NETWORKING CONCEPT: Reading from TCP stream
        - Read exact number of bytes (blocking until all arrive)
        - Handle partial reads
        """
        if not self.reader:
            return None

        try:
            # Read 4-byte length prefix
            length_bytes = await self.reader.readexactly(4)
            length = int.from_bytes(length_bytes, byteorder='big')

            # Read exact message bytes
            message_bytes = await self.reader.readexactly(length)

            # Deserialize
            message = self.serializer.deserialize(message_bytes)
            return message

        except asyncio.IncompleteReadError:
            logger.warning(f"[Worker {self.worker_id}] Connection closed by master")
            return None
        except Exception as e:
            logger.error(f"[Worker {self.worker_id}] Error receiving message: {e}")
            return None

    async def process_task(self, task: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process an anomaly detection task.

        Args:
            task: Dictionary containing 'data' field with values to analyze

        Returns:
            Results dictionary with anomalies detected
        """
        start_time = time.time()

        # Extract data from task
        data = task.get('data', [])
        task_id = task.get('task_id', 'unknown')

        # Run anomaly detection
        results = self.detector.detect(data)

        # Count anomalies
        anomalies = [r for r in results if r[2]]  # r[2] is is_anomaly boolean

        processing_time = time.time() - start_time
        self.tasks_processed += 1
        self.total_processing_time += processing_time

        # Get system metrics
        cpu_percent = psutil.cpu_percent(interval=0.1)
        memory_percent = psutil.virtual_memory().percent

        return {
            'type': 'result',
            'worker_id': self.worker_id,
            'task_id': task_id,
            'anomaly_count': len(anomalies),
            'total_points': len(data),
            'anomalies': [(idx, val) for idx, val, _ in anomalies],
            'processing_time': processing_time,
            'cpu_percent': cpu_percent,
            'memory_percent': memory_percent,
        }

    async def run(self) -> None:
        """
        Main worker loop.

        NETWORKING CONCEPT: Request-Response pattern
        - Wait for task from master (request)
        - Process task locally
        - Send result back (response)
        """
        logger.info(f"[Worker {self.worker_id}] Starting worker loop")

        while self.is_connected:
            # Wait for task from master
            task = await self._receive_message()

            if task is None:
                logger.warning(f"[Worker {self.worker_id}] Lost connection to master")
                self.is_connected = False
                break

            task_type = task.get('type')

            if task_type == 'task':
                # Process anomaly detection task
                result = await self.process_task(task)
                await self._send_message(result)
                logger.info(f"[Worker {self.worker_id}] Completed task {task.get('task_id')}")

            elif task_type == 'ping':
                # Health check response
                await self._send_message({
                    'type': 'pong',
                    'worker_id': self.worker_id,
                    'tasks_processed': self.tasks_processed,
                    'avg_processing_time': self.total_processing_time / max(self.tasks_processed, 1)
                })

            elif task_type == 'shutdown':
                logger.info(f"[Worker {self.worker_id}] Shutdown requested")
                break

        await self.disconnect()

    async def disconnect(self) -> None:
        """Clean up connection."""
        if self.writer:
            logger.info(f"[Worker {self.worker_id}] Disconnecting")
            self.writer.close()
            await self.writer.wait_closed()
        self.is_connected = False


async def start_worker(
    worker_id: str,
    master_host: str = '127.0.0.1',
    master_port: int = 8001,
    detector_type: str = 'zscore'
) -> None:
    """
    Start a worker node.

    Args:
        worker_id: Unique worker identifier
        master_host: Master node address
        master_port: Master node port
        detector_type: Type of anomaly detector to use
    """
    worker = WorkerNode(worker_id, master_host, master_port, detector_type=detector_type)

    # Try to connect
    if await worker.connect():
        # Run worker loop
        await worker.run()
    else:
        logger.error(f"[Worker {worker_id}] Failed to connect to master")


if __name__ == '__main__':
    """
    Run standalone worker.

    Usage: python -m src.worker
    """
    import sys

    worker_id = sys.argv[1] if len(sys.argv) > 1 else "worker-1"
    detector = sys.argv[2] if len(sys.argv) > 2 else "zscore"

    logger.info(f"Starting worker {worker_id} with {detector} detector")

    try:
        asyncio.run(start_worker(worker_id, detector_type=detector))
    except KeyboardInterrupt:
        logger.info(f"\n[Worker {worker_id}] Stopped by user")
