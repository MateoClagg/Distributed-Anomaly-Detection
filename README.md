# Distributed Anomaly Detection System

A TCP-based master-worker distributed system for real-time network traffic anomaly detection, demonstrating key networking and distributed computing concepts.

## Team Contributions

- **Member 1**: Mateo Clagg
- **Member 2**: Jacob Miklas

## Overview

This project implements a distributed anomaly detection system using Python's asyncio for concurrent network communication. The system distributes data processing across multiple worker nodes connected via TCP, demonstrating real-world networking patterns used in production systems.

### Key Features

- **TCP Master-Worker Architecture**: Centralized master node coordinating distributed worker nodes
- **Asynchronous I/O**: Non-blocking concurrent connection handling using asyncio
- **JSON Serialization**: Human-readable message format over TCP
- **Load Balancing**: Round-robin task distribution across workers
- **Real Network Traffic**: UNSW-NB15 dataset with 700,000+ network flow records
- **Anomaly Detection**: Isolation Forest machine learning algorithm
- **Real-Time Dashboard**: Interactive web visualization with Plotly Dash
- **Performance Metrics**: Live throughput, latency, and accuracy tracking

## Networking Concepts Demonstrated

This project showcases essential networking and distributed systems concepts:

### 1. **TCP Client-Server Architecture**
- Master node acts as TCP server (listens on port 8001)
- Worker nodes act as TCP clients (connect to master)
- Reliable, ordered byte stream communication

### 2. **Asynchronous I/O (asyncio)**
- Single-threaded concurrent handling of multiple connections
- Event loop manages I/O operations efficiently
- Non-blocking socket operations

### 3. **Message Framing Protocol**
- **Length-prefix framing** solves TCP stream boundary problem
- Format: `[4-byte length][JSON message]`
- Handles partial reads and message reassembly

### 4. **JSON Serialization**
- Human-readable data format for debugging
- Cross-platform compatibility
- Custom NumpyEncoder for numpy arrays

### 5. **Load Balancing**
- **Round-robin** algorithm distributes tasks evenly
- Tracks worker availability and task assignment
- Prevents worker overload

### 6. **Request-Response Pattern**
- Workers request tasks from master
- Master assigns tasks and waits for results
- Synchronous communication flow

### 7. **Data Streaming**
- Chunk-based processing (500 samples per chunk)
- Enables processing of datasets larger than memory
- Progress tracking and real-time updates

### 8. **Distributed Computing**
- Parallel processing across multiple nodes
- Aggregation of results from distributed workers
- Scalability through horizontal scaling

## Project Structure

```
NetworkingProj/
├── run_unsw_demo.py          # Main demo script (start here!)
├── requirements.txt          # Python dependencies
│
├── src/
│   ├── master.py             # TCP server: task distribution & coordination
│   ├── worker.py             # TCP client: task processing
│   ├── demo.py               # System orchestration and demonstration
│   │
│   ├── detection/            # Anomaly detection algorithms
│   │   ├── zscore.py         # Statistical method (3σ threshold)
│   │   ├── iqr.py            # Quartile-based outlier detection
│   │   └── isolation_forest.py  # ML-based anomaly detection
│   │
│   ├── datasets/             # Real network traffic data
│   │   └── unsw_nb15_loader.py  # UNSW-NB15 dataset loader
│   │
│   ├── serializers/          # TCP message serialization
│   │   ├── base.py           # Serializer interface
│   │   └── json_serializer.py   # JSON with numpy support
│   │
│   ├── dashboard.py          # Matplotlib real-time visualization
│   ├── web_dashboard.py      # Plotly Dash web dashboard
│   └── data_generator.py     # Synthetic data generation
│
└── data/                     # UNSW-NB15 dataset (gitignored)
    └── UNSW-NB15_1.csv       # ~700k network traffic records
```

## How It Works

### Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     MASTER NODE (Port 8001)                 │
│  ┌─────────────────────────────────────────────────────┐   │
│  │  • Load UNSW-NB15 dataset (700k network flows)      │   │
│  │  • Chunk data (500 samples/task)                    │   │
│  │  • Round-robin load balancing                       │   │
│  │  • Aggregate results from workers                   │   │
│  └─────────────────────────────────────────────────────┘   │
└───────┬─────────────────┬─────────────────┬───────────────┘
        │ TCP             │ TCP             │ TCP
        │                 │                 │
    ┌───▼────┐       ┌───▼────┐       ┌───▼────┐
    │ WORKER │       │ WORKER │       │ WORKER │
    │   #1   │       │   #2   │       │   #3   │
    │        │       │        │       │        │
    │ Forest │       │ Forest │       │ Forest │
    └────────┘       └────────┘       └────────┘
```

### TCP Communication Flow

1. **Connection**:
   - Workers connect to master on `localhost:8001`
   - TCP handshake establishes reliable connection
   - Master tracks active worker connections

2. **Task Distribution** (Round-robin):
   ```
   Worker 1 → Request task → Master assigns chunk #1
   Worker 2 → Request task → Master assigns chunk #2
   Worker 3 → Request task → Master assigns chunk #3
   Worker 1 → Request task → Master assigns chunk #4
   ...
   ```

3. **Message Format** (Length-prefix framing):
   ```
   ┌──────────────┬─────────────────────────────────┐
   │ 4 bytes      │ Variable length                 │
   │ (length N)   │ JSON message (N bytes)          │
   └──────────────┴─────────────────────────────────┘
   ```

4. **Processing**:
   - Worker receives 500 network flow samples
   - Runs Isolation Forest anomaly detection
   - Returns anomaly count + processing time

5. **Result Aggregation**:
   - Master collects results from all workers
   - Updates real-time dashboard
   - Calculates precision, recall, F1-score

## Installation

```bash
# Clone the repository
git clone https://github.com/jacobmiklas/NetworkingProj.git
cd NetworkingProj

# Install dependencies
pip install -r requirements.txt

# Download UNSW-NB15 dataset
# Place UNSW-NB15_1.csv in the data/ directory
# Dataset: https://research.unsw.edu.au/projects/unsw-nb15-dataset
```

## Usage

### Quick Demo (15,000 samples)
```bash
python run_unsw_demo.py
```

### Full Demo (700,000 samples)
```bash
python run_unsw_demo.py full
```

### View Results
- Web dashboard opens automatically at `http://localhost:8050`
- Shows real-time metrics: throughput, anomaly detection accuracy, worker load
- Press `Ctrl+C` to exit

## Performance

Processing 700,000 network traffic samples:
- **Throughput**: ~3,500 samples/second
- **Workers**: 3 nodes (Isolation Forest)
- **Accuracy**: 85% recall, 75% precision
- **Detection Rate**: 3.8% (close to actual 3.2% attack ratio)
- **Total Tasks**: 1,400 chunks @ 500 samples each

## Dataset

**UNSW-NB15**: Real network traffic dataset with attack labels
- 700,000+ network flow records
- 49 features: duration, bytes, packets, protocols, TTL, jitter, etc.
- Attack types: Exploits, DoS, Fuzzers, Reconnaissance, etc.
- Attack ratio: ~3.2% of traffic

## Key Networking Patterns

### 1. Length-Prefix Framing
Solves the TCP stream boundary problem:
```python
# Sender
message = json.dumps(data)
length = len(message)
socket.sendall(struct.pack('!I', length) + message.encode())

# Receiver
length_bytes = await reader.readexactly(4)
length = struct.unpack('!I', length_bytes)[0]
message = await reader.readexactly(length)
```

### 2. Async Connection Handling
```python
async def handle_worker(reader, writer):
    while True:
        task = await get_next_task()
        await send_message(writer, task)
        result = await receive_message(reader)
        process_result(result)
```

### 3. Round-Robin Load Balancing
```python
def assign_task(data):
    worker = workers[current_index % len(workers)]
    current_index += 1
    return worker.send_task(data)
```

## Technologies

- **Python 3.7+**: Core language
- **asyncio**: Asynchronous I/O
- **TCP Sockets**: Network communication
- **JSON**: Message serialization
- **Plotly Dash**: Web dashboard
- **scikit-learn**: Isolation Forest ML algorithm
- **pandas/numpy**: Data processing

## License

This project was created for educational purposes as part of a networking course.

## References

- UNSW-NB15 Dataset: https://research.unsw.edu.au/projects/unsw-nb15-dataset
- Python asyncio: https://docs.python.org/3/library/asyncio.html
- TCP Protocol: RFC 793
- Isolation Forest: Liu et al., 2008 - "Isolation Forest" (IEEE ICDM)
