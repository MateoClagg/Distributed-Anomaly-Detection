# Distributed Anomaly Detection System - Project Write-Up

## Team Member Contributions

**[Your Name]:**
- Designed and implemented **TCP master-worker architecture**
  - Built TCP server (`src/master.py`) with asynchronous connection handling
  - Developed TCP client workers (`src/worker.py`) with task processing loop
  - Implemented **length-prefix framing protocol** to solve TCP stream boundary problem
  - Created **round-robin load balancing** algorithm for fair task distribution
- Developed **networking infrastructure**
  - JSON serialization module (`src/serializers/`) with custom NumpyEncoder for numpy arrays
  - Message framing: `[4-byte length][JSON message]` format
  - Async message send/receive functions using asyncio
- Built **system orchestration** (`src/demo.py`, `run_unsw_demo.py`)
  - Coordinated master and worker startup/shutdown
  - Implemented data streaming pipeline (chunked processing)
  - Integrated real-time dashboard with network metrics

**[Partner Name]:**
- Developed **anomaly detection algorithms** (`src/detection/`)
  - Implemented Isolation Forest wrapper for multi-dimensional detection
  - Built Z-Score statistical detector (3σ threshold)
  - Created IQR (Interquartile Range) outlier detector
  - Tuned contamination parameters for optimal accuracy
- Built **data processing pipeline**
  - UNSW-NB15 dataset loader (`src/datasets/unsw_nb15_loader.py`) with preprocessing
  - Categorical encoding (protocol, service, state)
  - Feature normalization and streaming interface
  - Synthetic data generator (`src/data_generator.py`)
- Created **real-time web dashboard** (`src/web_dashboard.py`)
  - Plotly Dash visualization with live metric updates
  - TCP topology graph, worker load charts, accuracy metrics
  - Precision/recall/F1-score tracking displays

**[Both Partners - Collaborative Work]:**
- Performance tuning and optimization (achieved ~3,500 samples/sec throughput)
- Integration testing and debugging (TCP communication, data processing)
- Documentation (README.md, code comments, networking explanations)
- Video presentation recording and editing

---

## Technical Stack Used

### Programming Language
- **Python 3.7+**: Core development language for asyncio and networking support

### Platform
- **Windows 11**: Development and testing environment
- **Cross-platform compatible**: Standard Python libraries (asyncio, socket, json)

### Frameworks and Libraries
- **asyncio**: Asynchronous I/O for concurrent TCP connection handling
- **scikit-learn**: Isolation Forest machine learning algorithm
- **pandas/numpy**: Data processing and numerical computations
- **Plotly Dash**: Interactive real-time web dashboard
- **TCP Sockets**: Python's asyncio.StreamReader/StreamWriter

### Tools and Services
- **Git/GitHub**: Version control ([github.com/jacobmiklas/NetworkingProj](https://github.com/jacobmiklas/NetworkingProj))
- **VS Code**: IDE with Claude Code CLI integration
- **UNSW-NB15 Dataset**: 700k+ labeled network traffic samples
- **Claude AI**: Code development assistance via Claude Code CLI

---

## Use of AI in Completing the Project

### AI Tool Used
**Claude (Anthropic)** via **Claude Code CLI** in VS Code. All code was developed collaboratively with AI assistance.

### AI-Generated/Assisted Code

**Fully AI-Generated Components (80-95% AI):**

1. **TCP Master-Worker Architecture:**
   - `src/master.py` - Asynchronous TCP server with length-prefix framing
   - `src/worker.py` - TCP client with task processing loop
   - `src/serializers/json_serializer.py` - Custom NumpyEncoder for JSON serialization

2. **Anomaly Detection:**
   - `src/detection/isolation_forest.py` - Isolation Forest wrapper
   - `src/detection/zscore.py` - Z-Score statistical detector
   - `src/detection/iqr.py` - IQR outlier detector

3. **Data Pipeline:**
   - `src/datasets/unsw_nb15_loader.py` - UNSW-NB15 CSV loader and preprocessing
   - `src/data_generator.py` - Synthetic data generation
   - `src/web_dashboard.py` - Plotly Dash real-time visualization

**AI-Assisted Components (40-70% AI):**
- `src/demo.py` - System orchestration (custom parameter tuning by humans)
- `run_unsw_demo.py` - Demo launcher (modes and options designed by humans)
- `README.md` - Documentation (structure AI, content reviewed by humans)

**Human-Designed Components:**
- Architecture decisions (master-worker, TCP, Isolation Forest choice)
- Parameter tuning (contamination=3.2%, chunk_size=500, 3 workers)
- Integration testing and debugging

### AI Chat Interaction
**Tool Used:** Claude Code CLI (integrated VS Code extension)

**Note:** The AI interaction occurred through Claude Code CLI, an integrated development tool that runs directly in VS Code. Unlike web-based Claude, the CLI conversations are embedded in the local development environment and are not exported as shareable chat links. The complete development history is contained within our local session.

**Key AI Contributions:**
- Explained why TCP needs framing protocol (stream vs message boundaries)
- Implemented length-prefix framing: `struct.pack('!I', length) + message`
- Designed asyncio patterns for concurrent connections
- Optimized Isolation Forest from 26.5% to 85% recall by setting contamination parameter
- Debugged nested git repository and cleaned up project structure

**What We Learned:**
- TCP framing protocols solve stream boundary problems
- Asyncio enables single-threaded concurrent I/O
- Round-robin provides fair load distribution
- Isolation Forest handles multi-dimensional data better than Z-Score/IQR
- Contamination parameter should match dataset attack ratio

---

## Video Presentation

**Demo Video Link:** <!-- TODO: Add link after recording -->

**Video Contents (5-7 minutes):**

1. **Architecture Overview** (1 min)
   - Master-worker TCP setup on port 8001
   - 3 workers with round-robin load balancing

2. **Live Demo** (3-4 min)
   - Run `python run_unsw_demo.py full`
   - Show 700k samples processing
   - Dashboard metrics: throughput, accuracy, worker load

3. **Networking Concepts** (2 min)
   - Length-prefix framing code
   - Async I/O with concurrent connections
   - Round-robin load balancing

4. **Results** (1 min)
   - 85% recall, 75% precision, 3.8% detection rate

**Performance:**
- Throughput: ~3,500 samples/second
- Tasks: 1,400 chunks @ 500 samples each
- Accuracy: 85% recall, 75% precision

---

**Total Pages: 1**
