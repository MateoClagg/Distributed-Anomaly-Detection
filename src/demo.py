"""
Demo Script for Distributed Anomaly Detection Framework

This script demonstrates the complete system:
1. Starts master node
2. Launches worker nodes
3. Generates/loads data
4. Distributes tasks to workers
5. Collects and displays results

NETWORKING CONCEPTS SHOWN:
- Asynchronous server/client communication
- Load balancing across workers
- Message serialization and framing
- Performance metrics collection
"""

import asyncio
import logging
import time
import threading
from typing import List, Optional
from src.master import MasterNode
from src.worker import WorkerNode
from src.data_generator import DataGenerator
from src.datasets.unsw_nb15_loader import UNSWNS15Loader
from src.serializers import JSONSerializer
from src.web_dashboard import WebDashboard

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class DistributedAnomalyDetectionDemo:
    """Complete demo of the distributed system."""

    def __init__(self, use_dashboard=True, dashboard_type='web'):
        """
        Initialize demo.

        Args:
            use_dashboard: Whether to use the web dashboard
            dashboard_type: 'web' (Plotly Dash) - only option now
        """
        self.master: MasterNode = None
        self.workers: List[WorkerNode] = []
        self.data_gen = DataGenerator()
        self.unsw_loader: Optional[UNSWNS15Loader] = None
        self.use_dashboard = use_dashboard
        self.dashboard_type = 'web'  # Always use web dashboard
        self.web_dashboard: Optional[WebDashboard] = None

    async def start_master(self, host='127.0.0.1', port=8001):
        """Start the master node."""
        logger.info("=" * 60)
        logger.info("STARTING MASTER NODE")
        logger.info("=" * 60)

        self.master = MasterNode(host, port, serializer=JSONSerializer())

        # Start master in background
        asyncio.create_task(self.master.start())

        # Give it time to start
        await asyncio.sleep(1)
        logger.info("Master node ready!")

    async def start_workers(self, count=3, detector_types=None, contamination=0.1):
        """Start worker nodes."""
        logger.info("=" * 60)
        logger.info(f"STARTING {count} WORKER NODES")
        logger.info("=" * 60)

        if detector_types is None:
            detector_types = ['zscore', 'iqr', 'isolation_forest']

        # Ensure we have enough detector types
        while len(detector_types) < count:
            detector_types.extend(detector_types)

        worker_tasks = []
        for i in range(count):
            worker_id = f"worker-{i+1}"
            detector = detector_types[i % len(detector_types)]

            worker = WorkerNode(
                worker_id=worker_id,
                master_host='127.0.0.1',
                master_port=8001,
                detector_type=detector,
                contamination=contamination
            )
            self.workers.append(worker)

            # Connect and run worker in background
            task = asyncio.create_task(self._run_worker(worker))
            worker_tasks.append(task)

        # Wait for all workers to connect
        await asyncio.sleep(2)
        logger.info(f"All {count} workers connected!")

    async def _run_worker(self, worker: WorkerNode):
        """Helper to run a single worker."""
        if await worker.connect():
            await worker.run()

    def start_dashboard(self):
        """Start web dashboard."""
        if self.use_dashboard:
            self.web_dashboard = WebDashboard(port=8050)
            self.web_dashboard.run_in_background()
            logger.info("Web dashboard started! Open http://localhost:8050 in your browser.")

    async def process_data(
        self,
        data_source='synthetic',
        pattern='sine',
        total_points=1000,
        chunk_size=100,
        anomaly_ratio=0.05,
        slow_motion=False
    ):
        """Generate/load data and process through the system."""
        logger.info("=" * 60)
        logger.info("PROCESSING DATA")
        logger.info("=" * 60)

        # Determine delay based on slow motion mode
        chunk_delay = 1.0 if slow_motion else 0.2

        if data_source == 'unsw-nb15' or data_source == 'unsw-nb15-full':
            # Dataset already loaded in run_demo for contamination calculation
            stats = self.unsw_loader.get_stats()
            logger.info(f"Using pre-loaded dataset: {stats['num_features']} features, {stats['attack_ratio']:.1%} attack rate")
            logger.info(f"Total samples loaded: {stats['total_samples']}")
            logger.info(f"Expected number of chunks (at {chunk_size} samples/chunk): ~{stats['total_samples'] // chunk_size}")

            # Update dashboard with dataset information
            active_dashboard = self.web_dashboard if self.dashboard_type == 'web' else self.dashboard
            if active_dashboard and hasattr(active_dashboard, 'set_dataset_info'):
                expected_tasks = stats['total_samples'] // chunk_size
                active_dashboard.set_dataset_info(
                    name='UNSW-NB15',
                    total_samples=stats['total_samples'],
                    num_features=stats['num_features'],
                    attack_ratio=stats['attack_ratio'],
                    tasks_assigned=expected_tasks
                )

            start_time = time.time()
            chunks_processed = 0
            total_samples_processed = 0

            # Stream data in chunks
            stream = self.unsw_loader.generate_stream(chunk_size=chunk_size, shuffle=True)

            for chunk_data, expected_anomalies in stream:
                # Send chunk to master for processing
                task_id = await self.master.assign_task(chunk_data)

                if task_id:
                    chunks_processed += 1
                    total_samples_processed += len(chunk_data)

                    # Log progress every 100 chunks
                    if chunks_processed % 100 == 0:
                        logger.info(f"Progress: {chunks_processed} chunks processed ({total_samples_processed} samples)")

                # Small delay to let workers process and update dashboard
                await asyncio.sleep(chunk_delay)

                # Update dashboard with latest results
                if self.web_dashboard:
                    for result in self.master.completed_tasks[-3:]:  # Last few results
                        # Get the correct detector type from master's worker info
                        worker_id = result['worker_id']
                        worker_info = self.master.workers.get(worker_id)
                        detector_type = worker_info.detector_type if worker_info else 'unknown'

                        self.web_dashboard.add_result(
                            worker_id,
                            detector_type,
                            result['anomaly_count'],
                            result['total_points'],
                            result['processing_time'],
                            ground_truth=int(expected_anomalies)  # Add ground truth for accuracy
                        )

                    # Update worker stats
                    for worker_id, worker_info in self.master.workers.items():
                        self.web_dashboard.update_worker(
                            worker_id,
                            worker_info.detector_type,
                            worker_info.tasks_completed
                        )

            # Stream completed
            logger.info(f"\n{'=' * 60}")
            logger.info(f"STREAM COMPLETED")
            logger.info(f"{'=' * 60}")
            logger.info(f"Total chunks streamed: {chunks_processed}")
            logger.info(f"Total samples streamed: {total_samples_processed}")
            logger.info("Waiting for workers to finish processing remaining tasks...")

            # Wait for all tasks to complete
            await asyncio.sleep(2)

            elapsed = time.time() - start_time

            # Display results
            logger.info("=" * 60)
            logger.info("RESULTS")
            logger.info("=" * 60)

            stats = self.master.get_stats()

            logger.info(f"\nSystem Performance:")
            logger.info(f"  Total data points: {stats['total_data_points']}")
            logger.info(f"  Total anomalies detected: {stats['total_anomalies']}")
            logger.info(f"  Anomaly rate: {stats['total_anomalies']/max(stats['total_data_points'], 1)*100:.2f}%")
            logger.info(f"  Processing time: {elapsed:.2f}s")
            logger.info(f"  Throughput: {stats['throughput']:.2f} points/sec")
            logger.info(f"  Tasks assigned: {stats['tasks_assigned']}")
            logger.info(f"  Tasks completed: {stats['tasks_completed']}")

            logger.info(f"\nWorker Performance:")
            for worker_detail in stats['worker_details']:
                logger.info(f"  {worker_detail['worker_id']}:")
                logger.info(f"    Detector: {worker_detail['detector']}")
                logger.info(f"    Tasks assigned: {worker_detail['tasks_assigned']}")
                logger.info(f"    Tasks completed: {worker_detail['tasks_completed']}")

        elif data_source == 'synthetic':
            logger.info(f"Generating {total_points} synthetic data points...")
            logger.info(f"Pattern: {pattern}, Anomaly ratio: {anomaly_ratio}")
            if slow_motion:
                logger.info("SLOW MOTION MODE: Processing slowed for better visualization")

            start_time = time.time()
            chunks_processed = 0
            total_anomalies_detected = 0

            # Generate and process data in chunks
            stream = self.data_gen.generate_stream(
                total_points=total_points,
                chunk_size=chunk_size,
                pattern=pattern,
                anomaly_ratio=anomaly_ratio
            )

            for chunk_data, expected_anomalies in stream:
                # Send chunk to master for processing
                task_id = await self.master.assign_task(chunk_data)

                if task_id:
                    chunks_processed += 1

                # Small delay to let workers process and update dashboard
                await asyncio.sleep(chunk_delay)

                # Update dashboard with latest results
                if self.web_dashboard:
                    for result in self.master.completed_tasks[-3:]:  # Last few results
                        # Get the correct detector type from master's worker info
                        worker_id = result['worker_id']
                        worker_info = self.master.workers.get(worker_id)
                        detector_type = worker_info.detector_type if worker_info else 'unknown'

                        self.web_dashboard.add_result(
                            worker_id,
                            detector_type,  # Use correct detector type from worker
                            result['anomaly_count'],
                            result['total_points'],
                            result['processing_time']
                        )

                    # Update worker stats
                    for worker_id, worker_info in self.master.workers.items():
                        self.web_dashboard.update_worker(
                            worker_id,
                            worker_info.detector_type,
                            worker_info.tasks_completed
                        )

            # Wait for all tasks to complete
            await asyncio.sleep(2)

            elapsed = time.time() - start_time

            # Display results
            logger.info("=" * 60)
            logger.info("RESULTS")
            logger.info("=" * 60)

            stats = self.master.get_stats()

            logger.info(f"\nSystem Performance:")
            logger.info(f"  Total data points: {stats['total_data_points']}")
            logger.info(f"  Total anomalies detected: {stats['total_anomalies']}")
            logger.info(f"  Anomaly rate: {stats['total_anomalies']/max(stats['total_data_points'], 1)*100:.2f}%")
            logger.info(f"  Processing time: {elapsed:.2f}s")
            logger.info(f"  Throughput: {stats['throughput']:.2f} points/sec")
            logger.info(f"  Tasks assigned: {stats['tasks_assigned']}")
            logger.info(f"  Tasks completed: {stats['tasks_completed']}")

            logger.info(f"\nWorker Performance:")
            for worker_detail in stats['worker_details']:
                logger.info(f"  {worker_detail['worker_id']}:")
                logger.info(f"    Detector: {worker_detail['detector']}")
                logger.info(f"    Tasks assigned: {worker_detail['tasks_assigned']}")
                logger.info(f"    Tasks completed: {worker_detail['tasks_completed']}")

    async def shutdown(self):
        """Shutdown the entire system."""
        logger.info("=" * 60)
        logger.info("SHUTTING DOWN")
        logger.info("=" * 60)

        if self.master:
            await self.master.shutdown()

        logger.info("System shutdown complete!")

    async def run_demo(
        self,
        num_workers=3,
        data_points=1000,
        pattern='sine',
        slow_motion=False,
        data_source='synthetic'
    ):
        """Run a complete demo.

        Args:
            num_workers: Number of worker nodes to start
            data_points: Total data points to process
            pattern: Data pattern ('sine', 'bursty', 'random_walk', 'constant') - for synthetic only
            slow_motion: If True, slow down processing for better visualization
            data_source: 'synthetic' or 'unsw-nb15' (real network traffic dataset)
        """
        try:
            # Start dashboard first (if enabled) - MUST be in main thread
            if self.use_dashboard:
                self.start_dashboard()

            # Start master
            await self.start_master()

            # Determine contamination ratio (for Isolation Forest)
            # Default to 0.1, but will be overridden after dataset loads
            self.dataset_attack_ratio = 0.1

            # Start workers (contamination will be set properly once dataset loads)
            if data_source in ['unsw-nb15', 'unsw-nb15-full']:
                # For UNSW datasets, start workers AFTER loading to get attack ratio
                # First load dataset
                logger.info("Pre-loading dataset to determine attack ratio for Isolation Forest...")
                if self.unsw_loader is None:
                    self.unsw_loader = UNSWNS15Loader(data_dir='data')
                    if data_source == 'unsw-nb15':
                        self.unsw_loader.load_dataset('training', sample_size=data_points, balance_classes=True)
                    else:  # unsw-nb15-full
                        self.unsw_loader.load_dataset('UNSW-NB15_1', sample_size=data_points, balance_classes=False)

                stats = self.unsw_loader.get_stats()
                self.dataset_attack_ratio = stats['attack_ratio']
                logger.info(f"Dataset attack ratio: {stats['attack_ratio']:.1%} (will be used for Isolation Forest contamination)")

                # Now start workers with correct contamination
                await self.start_workers(count=num_workers, detector_types=["isolation_forest", "isolation_forest", "isolation_forest"], contamination=self.dataset_attack_ratio)
            else:
                # Synthetic data - use default contamination
                await self.start_workers(count=num_workers)

            # Process data
            await self.process_data(
                data_source=data_source,
                pattern=pattern,
                total_points=data_points,
                chunk_size=500,  # Larger chunks for more substantial tasks
                anomaly_ratio=0.05,
                slow_motion=slow_motion
            )

            # Keep running to show stats and dashboard
            if self.use_dashboard:
                logger.info("\n" + "=" * 60)
                logger.info("DATA PROCESSING COMPLETE")
                logger.info("=" * 60)
                logger.info(f"Processed {data_points} data points")
                logger.info(f"Final statistics displayed on dashboard at http://localhost:8050")
                logger.info("\n*** Web dashboard is running at http://localhost:8050 ***")
                logger.info("*** All data has been processed. Dashboard will continue updating display. ***")
                logger.info("*** Press Ctrl+C to exit. ***")
                # Keep demo alive for web dashboard
                try:
                    while True:
                        await asyncio.sleep(1)
                except KeyboardInterrupt:
                    pass
            else:
                await asyncio.sleep(2)

        except KeyboardInterrupt:
            logger.info("\nDemo interrupted by user")
        finally:
            await self.shutdown()


async def quick_demo():
    """Quick demo with default settings."""
    demo = DistributedAnomalyDetectionDemo()
    await demo.run_demo(num_workers=3, data_points=1000, pattern='sine')


async def full_demo():
    """Full demo with more data and workers."""
    demo = DistributedAnomalyDetectionDemo()
    await demo.run_demo(num_workers=4, data_points=5000, pattern='bursty')


if __name__ == '__main__':
    """
    Run the demo.

    Usage:
        python -m src.demo
    """
    import sys

    logger.info("""
╔══════════════════════════════════════════════════════════╗
║   DISTRIBUTED ANOMALY DETECTION FRAMEWORK - DEMO         ║
║                                                          ║
║   Demonstrates:                                          ║
║   • Master-Worker distributed architecture               ║
║   • TCP-based communication                              ║
║   • Load balancing (round-robin)                         ║
║   • Multiple anomaly detection algorithms                ║
║   • Performance metrics collection                       ║
╚══════════════════════════════════════════════════════════╝
    """)

    # Choose demo type
    if len(sys.argv) > 1 and sys.argv[1] == 'full':
        logger.info("Running FULL demo (4 workers, 5000 points)...")
        asyncio.run(full_demo())
    else:
        logger.info("Running QUICK demo (3 workers, 1000 points)...")
        logger.info("For full demo, run: python -m src.demo full")
        asyncio.run(quick_demo())
