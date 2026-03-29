"""
Run the distributed anomaly detection demo with UNSW-NB15 real network traffic dataset.

This demonstrates the system processing REAL network traffic data with 49 features:
- Flow features (duration, protocol, service, state)
- Packet statistics (packets, bytes, TTL)
- Timing features (inter-arrival times, jitter, RTT)
- Content features (HTTP methods, FTP commands)
- LABELED DATA: Each sample is labeled as normal (0) or attack (1)

This shows:
- Multi-dimensional anomaly detection (49 features vs 1D synthetic)
- Real network traffic patterns
- Comparison of detection algorithms on labeled data
- TCP load balancing with real-world data
"""

import asyncio
import sys
from src.demo import DistributedAnomalyDetectionDemo


async def main():
    """Run demo with UNSW-NB15 dataset."""
    print("""
╔══════════════════════════════════════════════════════════════════╗
║  DISTRIBUTED ANOMALY DETECTION - UNSW-NB15 REAL DATASET DEMO    ║
║                                                                  ║
║  Using REAL network traffic data with 49 features:              ║
║  • Network flow: duration, protocol, service, state             ║
║  • Packet stats: packets, bytes, TTL                            ║
║  • Timing: inter-arrival times, jitter, RTT                     ║
║  • Content: HTTP methods, FTP commands                          ║
║                                                                  ║
║  This demo shows:                                                ║
║  • Multi-dimensional anomaly detection (49 features!)           ║
║  • TCP load balancing across workers                            ║
║  • Real-time visualization with labeled attack data             ║
║  • Algorithm comparison on real network traffic                 ║
║                                                                  ║
║  A web dashboard will open showing live processing.             ║
║  Press Ctrl+C to exit.                                           ║
╚══════════════════════════════════════════════════════════════════╝
    """)

    # Check for demo mode flags
    slow_motion = 'slow' in sys.argv
    full_mode = 'full' in sys.argv
    matplotlib_mode = 'matplotlib' in sys.argv

    dashboard_type = 'matplotlib' if matplotlib_mode else 'web'

    if full_mode:
        print("Running FULL UNSW-NB15 demo (3 workers, 700000 real network traffic samples)...")
        print("Loading UNSW-NB15_1.csv with ~700k records (this may take a moment)...")
        if slow_motion:
            print("SLOW MOTION MODE: Processing slowed for video recording")
        print()
        demo = DistributedAnomalyDetectionDemo(use_dashboard=True, dashboard_type=dashboard_type)
        await demo.run_demo(
            num_workers=3,
            data_points=700000,  # Full dataset (700k samples = 1400 tasks @ 500/task)
            data_source='unsw-nb15-full',
            slow_motion=slow_motion
        )
    else:
        print("Running QUICK UNSW-NB15 demo (3 workers, 15000 real network traffic samples)...")
        if slow_motion:
            print("SLOW MOTION MODE: Processing slowed for video recording")
        print("For full demo, run: python run_unsw_demo.py full")
        print("For slow motion, add 'slow': python run_unsw_demo.py slow")
        print("For matplotlib instead of web: python run_unsw_demo.py matplotlib")
        print("For both, run: python run_unsw_demo.py full slow\n")
        demo = DistributedAnomalyDetectionDemo(use_dashboard=True, dashboard_type=dashboard_type)
        await demo.run_demo(
            num_workers=3,
            data_points=15000,  # Use more data (15k samples = 30 tasks @ 500/task)
            data_source='unsw-nb15',
            slow_motion=slow_motion
        )


if __name__ == '__main__':
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n\nDemo stopped by user.")
