# Networking Final Project

## Mateo Clagg and Jacob Miklas

## System Overview
- **Dataset**: UNSW-NB15 network traffic (700,000 records)
- **Architecture**: TCP-based master-worker distributed system
- **Workers**: 3 nodes, each running Isolation Forest
- **Port**: Master listens on 8001
- **Tasks**: 1,400 chunks (500 samples each)
- **Messages**: 2,800 TCP messages (1,400 requests + 1,400 responses)

## Architecture Diagram
```
┌─────────────────────────────────────┐
│    MASTER NODE (TCP Server :8001)  │
│  • Load dataset & chunk into tasks │
│  • Round-robin load balancing      │
│  • Aggregate worker results        │
└──┬──────────────┬──────────────┬───┘
   │ TCP          │ TCP          │ TCP
   ▼              ▼              ▼
┌──────┐      ┌──────┐      ┌──────┐
│Worker│      │Worker│      │Worker│
│  #1  │      │  #2  │      │  #3  │
│Forest│      │Forest│      │Forest│
└──────┘      └──────┘      └──────┘
```

## Three Key Technical Challenges

### 1. Message Framing Problem
**Problem**: TCP is stream-oriented - delivers bytes continuously without message boundaries

**Solution**: Length-prefix framing
```
┌──────────────┬─────────────────────┐
│ 4 bytes      │ Variable length     │
│ (length N)   │ JSON message        │
└──────────────┴─────────────────────┘
```
- First 4 bytes = message length
- Next N bytes = actual message
- Guarantees complete, well-formed messages

### 2. Concurrency Challenge
**Problem**: Master must handle 3 workers simultaneously without blocking

**Solution**: Asynchronous I/O (asyncio)
- Single-threaded concurrency (no race conditions)
- Event loop switches between workers during I/O wait
- Perfect for I/O-bound network workloads

### 3. Data Serialization
**Problem**: Python objects can't be sent over network sockets

**Solution**: JSON serialization
- Human-readable and debuggable
- Language-agnostic (any JSON-speaking language can be a worker)
- Custom NumpyEncoder converts NumPy arrays to lists

## Communication Pattern

**Request-Response over persistent TCP connections**:
1. Worker connects to master (TCP handshake)
2. Worker sends registration message
3. Worker requests task
4. Master assigns chunk (500 samples)
5. Worker processes using Isolation Forest
6. Worker returns results (anomaly count + time)
7. Repeat from step 3 until all tasks complete

**Round-robin load balancing**: Tasks distributed evenly (each worker gets ~467 tasks)


