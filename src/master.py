"""
Master Node for Distributed Anomaly Detection

NETWORKING CONCEPTS DEMONSTRATED:
1. TCP server with multiple concurrent clients
2. Load balancing (round-robin task distribution)
3. Worker health monitoring
4. Message framing protocol
5. Asynchronous I/O (handling many workers concurrently)
6. Performance metrics collection

ARCHITECTURE:
- Accept worker connections
- Distribute incoming data to workers
- Aggregate results from workers
- Monitor worker health and performance
- Track system-wide metrics
"""

import asyncio
import time
import logging
from typing import Dict, List, Optional, Any
from collections import deque
from dataclasses import dataclass, field
from src.serializers import Serializer, JSONSerializer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class WorkerInfo:
    """Information about a connected worker."""
    worker_id: str
    reader: asyncio.StreamReader
    writer: asyncio.StreamWriter
    detector_type: str
    tasks_assigned: int = 0
    tasks_completed: int = 0
    last_seen: float = field(default_factory=time.time)
    avg_processing_time: float = 0.0


class MasterNode:
    """Master node that coordinates distributed anomaly detection."""

    def __init__(
        self,
        host: str = '127.0.0.1',
        port: int = 8001,
        serializer: Optional[Serializer] = None
    ):
        """
        Initialize master node.

        Args:
            host: IP address to bind to
            port: Port to listen on
            serializer: Serialization format (default JSON)
        """
        self.host = host
        self.port = port
        self.serializer = serializer or JSONSerializer()

        # Worker management
        self.workers: Dict[str, WorkerInfo] = {}
        self.worker_queue = deque()  # For round-robin load balancing

        # Task tracking
        self.task_counter = 0
        self.pending_tasks: Dict[int, Dict[str, Any]] = {}
        self.completed_tasks: List[Dict[str, Any]] = []

        # Metrics
        self.total_anomalies = 0
        self.total_data_points = 0
        self.start_time = time.time()

        # Server
        self.server: Optional[asyncio.Server] = None

    async def _send_message(self, writer: asyncio.StreamWriter, message: Dict[str, Any]) -> None:
        """
        Send length-prefixed message.

        NETWORKING CONCEPT: Message Framing (same as worker)
        """
        try:
            message_bytes = self.serializer.serialize(message)
            length = len(message_bytes)
            length_prefix = length.to_bytes(4, byteorder='big')

            writer.write(length_prefix + message_bytes)
            await writer.drain()
        except Exception as e:
            logger.error(f"[Master] Error sending message: {e}")

    async def _receive_message(self, reader: asyncio.StreamReader) -> Optional[Dict[str, Any]]:
        """Receive length-prefixed message."""
        try:
            length_bytes = await reader.readexactly(4)
            length = int.from_bytes(length_bytes, byteorder='big')
            message_bytes = await reader.readexactly(length)
            return self.serializer.deserialize(message_bytes)
        except asyncio.IncompleteReadError:
            return None
        except Exception as e:
            logger.error(f"[Master] Error receiving message: {e}")
            return None

    async def handle_worker(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        """
        Handle a worker connection.

        NETWORKING CONCEPT: Server handling multiple clients concurrently
        - Each worker gets its own coroutine
        - Asyncio manages all workers in a single thread
        """
        addr = writer.get_extra_info('peername')
        logger.info(f"[Master] New connection from {addr}")

        worker_id = None

        try:
            # Wait for registration message
            reg_msg = await self._receive_message(reader)
            if not reg_msg or reg_msg.get('type') != 'register':
                logger.warning(f"[Master] Invalid registration from {addr}")
                writer.close()
                await writer.wait_closed()
                return

            worker_id = reg_msg['worker_id']
            detector_type = reg_msg.get('detector', 'unknown')

            # Register worker
            worker_info = WorkerInfo(
                worker_id=worker_id,
                reader=reader,
                writer=writer,
                detector_type=detector_type
            )
            self.workers[worker_id] = worker_info
            self.worker_queue.append(worker_id)

            logger.info(f"[Master] Worker {worker_id} registered (detector: {detector_type})")
            logger.info(f"[Master] Active workers: {len(self.workers)}")

            # Keep connection alive, handle responses
            while True:
                message = await self._receive_message(reader)
                if message is None:
                    break

                msg_type = message.get('type')

                if msg_type == 'result':
                    await self._handle_result(worker_id, message)
                elif msg_type == 'pong':
                    self._update_worker_health(worker_id, message)

        except Exception as e:
            logger.error(f"[Master] Error with worker {worker_id}: {e}")

        finally:
            # Clean up worker
            if worker_id and worker_id in self.workers:
                logger.info(f"[Master] Worker {worker_id} disconnected")
                del self.workers[worker_id]
                if worker_id in self.worker_queue:
                    self.worker_queue.remove(worker_id)

            writer.close()
            await writer.wait_closed()

    async def _handle_result(self, worker_id: str, result: Dict[str, Any]) -> None:
        """Process result from worker."""
        task_id = result.get('task_id')
        anomaly_count = result.get('anomaly_count', 0)
        total_points = result.get('total_points', 0)
        processing_time = result.get('processing_time', 0)

        # Update statistics
        self.total_anomalies += anomaly_count
        self.total_data_points += total_points

        # Update worker stats
        if worker_id in self.workers:
            worker = self.workers[worker_id]
            worker.tasks_completed += 1
            worker.last_seen = time.time()

        # Store result
        self.completed_tasks.append(result)

        logger.info(
            f"[Master] Task {task_id} completed by {worker_id}: "
            f"{anomaly_count}/{total_points} anomalies in {processing_time:.3f}s"
        )

    def _update_worker_health(self, worker_id: str, pong: Dict[str, Any]) -> None:
        """Update worker health information."""
        if worker_id in self.workers:
            worker = self.workers[worker_id]
            worker.last_seen = time.time()
            worker.avg_processing_time = pong.get('avg_processing_time', 0)

    async def assign_task(self, data: List[float]) -> Optional[int]:
        """
        Assign task to a worker using round-robin load balancing.

        NETWORKING CONCEPT: Load Balancing
        - Distributes work evenly across workers
        - Round-robin: cycles through workers in order
        - Could enhance with least-connections or response-time based

        Args:
            data: Data to analyze for anomalies

        Returns:
            Task ID if assigned, None if no workers available
        """
        if not self.workers:
            logger.warning("[Master] No workers available")
            return None

        # Round-robin: get next worker
        if not self.worker_queue:
            logger.warning("[Master] Worker queue empty")
            return None

        worker_id = self.worker_queue[0]
        self.worker_queue.rotate(-1)  # Move to back of queue

        # Get worker info
        worker = self.workers.get(worker_id)
        if not worker:
            return None

        # Create task
        self.task_counter += 1
        task_id = self.task_counter

        task = {
            'type': 'task',
            'task_id': task_id,
            'data': data
        }

        # Send to worker
        await self._send_message(worker.writer, task)

        # Track assignment
        worker.tasks_assigned += 1
        self.pending_tasks[task_id] = {
            'worker_id': worker_id,
            'sent_time': time.time(),
            'data_size': len(data)
        }

        logger.info(f"[Master] Assigned task {task_id} to {worker_id} ({len(data)} points)")
        return task_id

    async def ping_workers(self) -> None:
        """
        Periodically ping workers for health checks.

        NETWORKING CONCEPT: Keep-alive / Heartbeat
        - Detect dead connections
        - Gather performance metrics
        """
        while True:
            await asyncio.sleep(10)  # Ping every 10 seconds

            for worker_id, worker in list(self.workers.items()):
                try:
                    await self._send_message(worker.writer, {'type': 'ping'})
                except Exception as e:
                    logger.warning(f"[Master] Could not ping {worker_id}: {e}")

    def get_stats(self) -> Dict[str, Any]:
        """Get master node statistics."""
        uptime = time.time() - self.start_time
        throughput = self.total_data_points / uptime if uptime > 0 else 0

        return {
            'uptime': uptime,
            'workers': len(self.workers),
            'tasks_assigned': self.task_counter,
            'tasks_completed': len(self.completed_tasks),
            'total_anomalies': self.total_anomalies,
            'total_data_points': self.total_data_points,
            'throughput': throughput,
            'worker_details': [
                {
                    'worker_id': w.worker_id,
                    'detector': w.detector_type,
                    'tasks_assigned': w.tasks_assigned,
                    'tasks_completed': w.tasks_completed,
                }
                for w in self.workers.values()
            ]
        }

    async def start(self) -> None:
        """
        Start the master server.

        NETWORKING CONCEPT: TCP Server
        - Binds to host:port
        - Listens for incoming connections
        - Spawns handler for each connection
        """
        self.server = await asyncio.start_server(
            self.handle_worker,
            self.host,
            self.port
        )

        addr = self.server.sockets[0].getsockname()
        logger.info(f"[Master] Server started on {addr}")
        logger.info(f"[Master] Waiting for worker connections...")

        # Start health monitoring
        asyncio.create_task(self.ping_workers())

        async with self.server:
            await self.server.serve_forever()

    async def shutdown(self) -> None:
        """Shutdown master and notify workers."""
        logger.info("[Master] Shutting down...")

        # Notify all workers
        for worker in self.workers.values():
            try:
                await self._send_message(worker.writer, {'type': 'shutdown'})
            except:
                pass

        if self.server:
            self.server.close()
            await self.server.wait_closed()


async def start_master(host: str = '127.0.0.1', port: int = 8001) -> MasterNode:
    """Start master node."""
    master = MasterNode(host, port)
    await master.start()
    return master


if __name__ == '__main__':
    """
    Run standalone master.

    Usage: python -m src.master
    """
    logger.info("Starting master node...")

    try:
        asyncio.run(start_master())
    except KeyboardInterrupt:
        logger.info("\n[Master] Stopped by user")
