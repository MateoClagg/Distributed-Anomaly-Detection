"""
Plotly Dash Web Dashboard for Distributed Anomaly Detection

Features:
- Interactive web interface at http://localhost:8050
- Real-time animated visualizations
- Network topology with data flow animation
- Professional presentation quality
"""

import dash
from dash import dcc, html
from dash.dependencies import Input, Output
import plotly.graph_objs as go
import plotly.express as px
from collections import defaultdict, deque
import threading
import time


class WebDashboard:
    """Interactive web dashboard using Plotly Dash."""

    def __init__(self, port=8050):
        """Initialize the web dashboard."""
        self.port = port

        # Data storage
        self.worker_tasks = defaultdict(int)
        self.worker_detectors = {}
        self.anomalies_timeline = deque(maxlen=200)
        self.throughput_timeline = deque(maxlen=200)
        self.latency_timeline = deque(maxlen=200)
        self.total_messages = 0
        self.total_anomalies = 0
        self.total_points = 0
        self.start_time = time.time()
        self.detector_stats = defaultdict(lambda: {
            'tasks': 0,
            'anomalies': 0,
            'time': 0.0,
            'true_positives': 0,
            'false_positives': 0,
            'true_negatives': 0,
            'false_negatives': 0,
            'ground_truth_total': 0,
            'accuracy_rates': []  # Per-chunk accuracy rates
        })
        self.latencies = deque(maxlen=50)

        # For instantaneous throughput calculation
        self.last_update_time = time.time()
        self.last_total_points = 0

        # Active task tracking for animation
        self.recent_tasks = deque(maxlen=10)  # (worker_id, timestamp)

        # Dataset information
        self.dataset_info = {
            'name': 'UNSW-NB15',
            'total_samples': 0,
            'num_features': 0,
            'attack_ratio': 0.0,
            'tasks_assigned': 0,
            'tasks_completed': 0
        }

        # Completion tracking
        self.processing_complete = False

        # Thread lock
        self.lock = threading.Lock()

        # Create Dash app
        self.app = dash.Dash(__name__)
        self.app.title = "Distributed Anomaly Detection"

        # Setup layout
        self._setup_layout()

        # Setup callbacks
        self._setup_callbacks()

    def _setup_layout(self):
        """Setup the dashboard layout."""
        self.app.layout = html.Div([
            # Header
            html.Div([
                html.H1("Distributed Anomaly Detection - TCP Network Visualization",
                       style={'textAlign': 'center', 'color': '#2c3e50', 'marginBottom': 20}),
            ], style={'backgroundColor': '#ecf0f1', 'padding': '20px'}),

            # Main content
            html.Div([
                # Top row: Architecture diagram (featured)
                html.Div([
                    # Architecture diagram - full width at top
                    html.Div([
                        dcc.Graph(id='architecture-graph', style={'height': '300px'})
                    ], className='twelve columns'),
                ], className='row'),

                # Second row: Dataset Info
                html.Div([
                    # Dataset Statistics
                    html.Div([
                        dcc.Graph(id='dataset-graph', style={'height': '240px'})
                    ], className='twelve columns'),
                ], className='row'),

                # Third row: Metric Cards 2x2 Grid
                html.Div(id='stats-panel'),

                # Fourth row: Load + Latency
                html.Div([
                    # Load distribution
                    html.Div([
                        dcc.Graph(id='load-graph', style={'height': '300px'})
                    ], className='six columns'),

                    # TCP Latency
                    html.Div([
                        dcc.Graph(id='latency-graph', style={'height': '300px'})
                    ], className='six columns'),
                ], className='row'),

                # Fifth row: Anomalies + Throughput
                html.Div([
                    # Anomalies over time
                    html.Div([
                        dcc.Graph(id='anomalies-graph', style={'height': '300px'})
                    ], className='eight columns'),

                    # Throughput
                    html.Div([
                        dcc.Graph(id='throughput-graph', style={'height': '300px'})
                    ], className='four columns'),
                ], className='row'),
            ], style={'padding': '20px'}),

            # Update interval
            dcc.Interval(
                id='interval-component',
                interval=500,  # Update every 500ms
                n_intervals=0
            )
        ], style={'backgroundColor': '#f8f9fa'})

    def _setup_callbacks(self):
        """Setup dashboard callbacks for real-time updates."""

        @self.app.callback(
            [Output('architecture-graph', 'figure'),
             Output('load-graph', 'figure'),
             Output('latency-graph', 'figure'),
             Output('anomalies-graph', 'figure'),
             Output('throughput-graph', 'figure'),
             Output('dataset-graph', 'figure'),
             Output('stats-panel', 'children'),
             Output('interval-component', 'disabled')],
            [Input('interval-component', 'n_intervals')]
        )
        def update_graphs(n):
            with self.lock:
                # Stop updating when processing is complete
                stop_updates = self.processing_complete

                return (
                    self._create_architecture_graph(),
                    self._create_load_graph(),
                    self._create_latency_graph(),
                    self._create_anomalies_graph(),
                    self._create_throughput_graph(),
                    self._create_dataset_graph(),
                    self._create_stats_panel(),
                    stop_updates  # Disable interval when complete
                )

    def _create_architecture_graph(self):
        """Create animated network topology graph."""
        fig = go.Figure()

        # Master node
        fig.add_trace(go.Scatter(
            x=[0.5], y=[0.8],
            mode='markers+text',
            marker=dict(size=60, color='#3498db', line=dict(width=2, color='#2980b9')),
            text=['MASTER<br>:8001'],
            textposition='middle center',
            textfont=dict(size=10, color='white', family='Arial Black'),
            name='Master',
            hoverinfo='text',
            hovertext='TCP Server on port 8001'
        ))

        # Worker nodes
        worker_positions = [(0.2, 0.3), (0.5, 0.3), (0.8, 0.3)]
        worker_colors = ['#3498db', '#2ecc71', '#f39c12']

        for i, (worker_id, detector) in enumerate(list(self.worker_detectors.items())[:3]):
            if i < len(worker_positions):
                x, y = worker_positions[i]

                # Worker node
                fig.add_trace(go.Scatter(
                    x=[x], y=[y],
                    mode='markers+text',
                    marker=dict(size=45, color=worker_colors[i], line=dict(width=2, color='#34495e')),
                    text=[f'{worker_id}<br>{detector[:8]}'],
                    textposition='middle center',
                    textfont=dict(size=8, color='white', family='Arial'),
                    name=worker_id,
                    hoverinfo='text',
                    hovertext=f'{worker_id}: {detector}<br>Tasks: {self.worker_tasks.get(worker_id, 0)}'
                ))

                # TCP connection arrow
                fig.add_annotation(
                    x=x, y=y+0.08,
                    ax=0.5, ay=0.72,
                    xref='x', yref='y',
                    axref='x', ayref='y',
                    showarrow=True,
                    arrowhead=2,
                    arrowsize=1.5,
                    arrowwidth=2,
                    arrowcolor=worker_colors[i],
                    opacity=0.6
                )

                # Add "TCP" label on arrow
                mid_x, mid_y = (x + 0.5) / 2, (y + 0.08 + 0.72) / 2
                fig.add_annotation(
                    x=mid_x, y=mid_y,
                    text="TCP",
                    showarrow=False,
                    font=dict(size=8, color=worker_colors[i]),
                    bgcolor='white',
                    opacity=0.8
                )

        fig.update_layout(
            title=dict(text='System Architecture (TCP)', font=dict(size=16, family='Arial Black')),
            showlegend=False,
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[0, 1]),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[0, 1]),
            plot_bgcolor='white',
            paper_bgcolor='white',
            margin=dict(l=20, r=20, t=50, b=20),
            height=350
        )

        return fig

    def _create_load_graph(self):
        """Create load distribution bar chart."""
        if not self.worker_tasks:
            return go.Figure().update_layout(title='Load Distribution')

        workers = list(self.worker_tasks.keys())
        tasks = [self.worker_tasks[w] for w in workers]
        colors = ['#3498db', '#2ecc71', '#f39c12', '#e74c3c']

        fig = go.Figure(data=[
            go.Bar(
                x=workers,
                y=tasks,
                marker_color=colors[:len(workers)],
                text=tasks,
                textposition='outside',
                textfont=dict(size=12, color='#2c3e50', family='Arial Black')
            )
        ])

        fig.update_layout(
            title=dict(text='Load Distribution (Round-Robin)', font=dict(size=14)),
            xaxis_title='Worker',
            yaxis_title='Tasks Processed',
            plot_bgcolor='white',
            paper_bgcolor='white',
            margin=dict(l=40, r=20, t=50, b=40),
            height=350
        )

        return fig

    def _create_latency_graph(self):
        """Create TCP latency line graph."""
        if not self.latency_timeline:
            return go.Figure().update_layout(title='TCP Latency')

        times = [t for t, _ in self.latency_timeline]
        latencies = [l for _, l in self.latency_timeline]

        fig = go.Figure(data=[
            go.Scatter(
                x=times,
                y=latencies,
                mode='lines+markers',
                line=dict(color='#3498db', width=3),
                marker=dict(size=5, color='#2980b9'),
                fill='tozeroy',
                fillcolor='rgba(52, 152, 219, 0.2)',
                name='Latency'
            )
        ])

        fig.update_layout(
            title=dict(text='TCP Round-Trip Latency', font=dict(size=14)),
            xaxis_title='Time (seconds)',
            yaxis_title='Latency (ms)',
            plot_bgcolor='white',
            paper_bgcolor='white',
            margin=dict(l=40, r=20, t=50, b=40),
            height=350,
            hovermode='x unified'
        )

        return fig

    def _create_anomalies_graph(self):
        """Create anomalies over time graph."""
        if not self.anomalies_timeline:
            return go.Figure().update_layout(title='Anomalies Detected')

        times = [t for t, _ in self.anomalies_timeline]
        anomalies = [a for _, a in self.anomalies_timeline]

        fig = go.Figure(data=[
            go.Scatter(
                x=times,
                y=anomalies,
                mode='lines+markers',
                line=dict(color='#e74c3c', width=3),
                marker=dict(size=6, color='#c0392b'),
                fill='tozeroy',
                fillcolor='rgba(231, 76, 60, 0.2)',
                name='Anomalies'
            )
        ])

        fig.update_layout(
            title=dict(text='Anomalies Detected (Real-time)', font=dict(size=14)),
            xaxis_title='Time (seconds)',
            yaxis_title='Cumulative Anomalies',
            plot_bgcolor='white',
            paper_bgcolor='white',
            margin=dict(l=40, r=20, t=50, b=40),
            height=300,
            hovermode='x unified'
        )

        return fig

    def _create_throughput_graph(self):
        """Create throughput graph."""
        if not self.throughput_timeline:
            return go.Figure().update_layout(title='Throughput')

        times = [t for t, _ in self.throughput_timeline]
        throughput = [th for _, th in self.throughput_timeline]

        fig = go.Figure(data=[
            go.Scatter(
                x=times,
                y=throughput,
                mode='lines+markers',
                line=dict(color='#2ecc71', width=3),
                marker=dict(size=5, color='#27ae60'),
                fill='tozeroy',
                fillcolor='rgba(46, 204, 113, 0.2)',
                name='Throughput'
            )
        ])

        fig.update_layout(
            title=dict(text='Network Throughput', font=dict(size=14)),
            xaxis_title='Time (s)',
            yaxis_title='Points/Second',
            plot_bgcolor='white',
            paper_bgcolor='white',
            margin=dict(l=40, r=20, t=50, b=40),
            height=300,
            hovermode='x unified'
        )

        return fig

    def _create_dataset_graph(self):
        """Create dataset and system statistics visualization."""
        # Create indicator-style metrics display
        fig = go.Figure()

        # Dataset info box
        total_samples = self.dataset_info.get('total_samples', 0)
        num_features = self.dataset_info.get('num_features', 0)
        attack_ratio = self.dataset_info.get('attack_ratio', 0) * 100
        tasks_assigned = self.dataset_info.get('tasks_assigned', 0)
        tasks_completed = self.dataset_info.get('tasks_completed', 0)

        # Progress percentage (capped at 100%)
        progress = min(100.0, (tasks_completed / tasks_assigned * 100) if tasks_assigned > 0 else 0)

        # Create text annotations with dataset info
        annotations = [
            # Title
            dict(
                x=0.5, y=0.95,
                text="<b>DATASET & SYSTEM STATUS</b>",
                showarrow=False,
                font=dict(size=16, color='#2c3e50', family='Arial Black'),
                xref='paper', yref='paper'
            ),
            # Dataset name
            dict(
                x=0.5, y=0.80,
                text=f"<b>Dataset:</b> {self.dataset_info.get('name', 'UNSW-NB15')}",
                showarrow=False,
                font=dict(size=14, color='#34495e'),
                xref='paper', yref='paper'
            ),
            # Total samples
            dict(
                x=0.5, y=0.68,
                text=f"<b>Total Samples:</b> {total_samples:,}",
                showarrow=False,
                font=dict(size=13, color='#2980b9'),
                xref='paper', yref='paper'
            ),
            # Features
            dict(
                x=0.5, y=0.56,
                text=f"<b>Features:</b> {num_features} dimensions",
                showarrow=False,
                font=dict(size=13, color='#27ae60'),
                xref='paper', yref='paper'
            ),
            # Attack ratio
            dict(
                x=0.5, y=0.44,
                text=f"<b>Attack Ratio:</b> {attack_ratio:.1f}%",
                showarrow=False,
                font=dict(size=13, color='#e74c3c'),
                xref='paper', yref='paper'
            ),
            # Tasks
            dict(
                x=0.5, y=0.32,
                text=f"<b>Tasks:</b> {tasks_completed}/{tasks_assigned}",
                showarrow=False,
                font=dict(size=13, color='#8e44ad'),
                xref='paper', yref='paper'
            ),
            # Progress
            dict(
                x=0.5, y=0.20,
                text=f"<b>Progress:</b> {progress:.1f}%",
                showarrow=False,
                font=dict(size=13, color='#16a085', family='Arial Black'),
                xref='paper', yref='paper'
            ),
        ]

        fig.update_layout(
            annotations=annotations,
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[0, 1]),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[0, 1]),
            plot_bgcolor='white',
            paper_bgcolor='white',
            margin=dict(l=20, r=20, t=20, b=20),
            height=240
        )

        return fig

    def _create_stats_panel(self):
        """Create comprehensive stats panel."""
        elapsed = time.time() - self.start_time
        throughput = self.total_points / elapsed if elapsed > 0 else 0
        active_workers = len(self.worker_tasks)
        avg_latency = sum(self.latencies) / len(self.latencies) if self.latencies else 0
        anomaly_rate = (self.total_anomalies / max(self.total_points, 1)) * 100

        # Calculate task metrics (cap at assigned value)
        tasks_assigned = self.dataset_info.get('tasks_assigned', 0)
        tasks_completed = min(tasks_assigned, self.dataset_info.get('tasks_completed', 0))
        tasks_remaining = max(0, tasks_assigned - tasks_completed)

        # Card style for each metric section
        card_style = {
            'backgroundColor': 'white',
            'padding': '20px',
            'borderRadius': '8px',
            'boxShadow': '0 2px 4px rgba(0,0,0,0.1)',
            'border': '1px solid #e0e0e0',
            'minHeight': '180px'
        }

        # Get accuracy metrics for card 4
        accuracy_metrics = self._get_accuracy_metrics_compact()

        return html.Div([
            html.H3("DISTRIBUTED SYSTEM METRICS", style={
                'borderBottom': '3px solid #2c3e50',
                'paddingBottom': '10px',
                'marginBottom': '25px',
                'textAlign': 'center'
            }),

            # 2x2 Grid using CSS Grid
            html.Div([
                # Card 1: Network Layer
                html.Div([
                    html.H4("🌐 Network Layer", style={
                        'color': '#3498db',
                        'borderBottom': '2px solid #3498db',
                        'paddingBottom': '8px',
                        'marginBottom': '12px',
                        'fontSize': '16px'
                    }),
                    html.Div([
                        html.Strong("Connections: "),
                        html.Span(f"{active_workers} workers", style={'color': '#2ecc71'})
                    ], style={'marginBottom': '8px'}),
                    html.Div([
                        html.Strong("Port: "),
                        html.Span("8001", style={'color': '#3498db'})
                    ], style={'marginBottom': '8px'}),
                    html.Div([
                        html.Strong("Messages: "),
                        html.Span(f"{self.total_messages:,}", style={'color': '#9b59b6'})
                    ], style={'marginBottom': '8px'}),
                    html.Div([
                        html.Strong("RTT: "),
                        html.Span(f"{avg_latency:.2f} ms", style={'color': '#e67e22'})
                    ]),
                ], style=card_style),

                # Card 2: Load Balancing
                html.Div([
                    html.H4("⚖️ Load Balancing", style={
                        'color': '#f39c12',
                        'borderBottom': '2px solid #f39c12',
                        'paddingBottom': '8px',
                        'marginBottom': '12px',
                        'fontSize': '16px'
                    }),
                    html.Div([
                        html.Strong("Strategy: "),
                        html.Span("Round-Robin", style={'color': '#f39c12'})
                    ], style={'marginBottom': '8px'}),
                    html.Div([
                        html.Strong("Assigned Tasks: "),
                        html.Span(f"{tasks_assigned:,}", style={'color': '#8e44ad'})
                    ], style={'marginBottom': '8px'}),
                    html.Div([
                        html.Strong("Completed Tasks: "),
                        html.Span(f"{tasks_completed:,}", style={'color': '#2ecc71'})
                    ], style={'marginBottom': '8px'}),
                    html.Div([
                        html.Strong("Remaining Tasks: "),
                        html.Span(f"{tasks_remaining:,}", style={'color': '#e67e22'})
                    ]),
                ], style=card_style),

                # Card 3: Processing Performance
                html.Div([
                    html.H4("📊 Performance", style={
                        'color': '#27ae60',
                        'borderBottom': '2px solid #27ae60',
                        'paddingBottom': '8px',
                        'marginBottom': '12px',
                        'fontSize': '16px'
                    }),
                    html.Div([
                        html.Strong("Samples: "),
                        html.Span(f"{self.total_points:,}", style={'color': '#34495e'})
                    ], style={'marginBottom': '8px'}),
                    html.Div([
                        html.Strong("Throughput: "),
                        html.Span(f"{throughput:,.0f}/sec", style={'color': '#2ecc71'})
                    ], style={'marginBottom': '8px'}),
                    html.Div([
                        html.Strong("Anomalies: "),
                        html.Span(f"{self.total_anomalies:,}", style={'color': '#e74c3c'})
                    ], style={'marginBottom': '8px'}),
                    html.Div([
                        html.Strong("Runtime: "),
                        html.Span(f"{elapsed:.1f} sec", style={'color': '#95a5a6'})
                    ]),
                ], style=card_style),

                # Card 4: Detection Accuracy
                html.Div([
                    html.H4("🎯 Detection", style={
                        'color': '#e74c3c',
                        'borderBottom': '2px solid #e74c3c',
                        'paddingBottom': '8px',
                        'marginBottom': '12px',
                        'fontSize': '16px'
                    }),
                    html.Div([
                        html.Strong("Algorithm: "),
                        html.Span("Isolation Forest", style={'color': '#8e44ad'})
                    ], style={'marginBottom': '8px'}),
                    html.Div([
                        html.Strong("Rate: "),
                        html.Span(f"{anomaly_rate:.2f}%", style={'color': '#e74c3c'})
                    ], style={'marginBottom': '8px'}),
                    html.Div(accuracy_metrics)
                ], style=card_style),
            ], style={
                'display': 'grid',
                'gridTemplateColumns': '1fr 1fr',
                'gap': '20px',
                'marginBottom': '20px'
            })
        ], style={
            'backgroundColor': '#f8f9fa',
            'padding': '25px',
            'borderRadius': '10px',
            'marginBottom': '20px'
        })

    def _get_accuracy_metrics_compact(self):
        """Get compact accuracy metrics for card display."""
        # Check if any detector has ground truth data
        has_ground_truth = any(
            self.detector_stats[d].get('ground_truth_total', 0) > 0
            for d in self.detector_stats
        )

        if not has_ground_truth:
            return html.Div([
                html.Div([
                    html.Strong("Precision: "),
                    html.Span("N/A", style={'color': '#95a5a6'})
                ], style={'marginBottom': '4px'}),
                html.Div([
                    html.Strong("Recall: "),
                    html.Span("N/A", style={'color': '#95a5a6'})
                ])
            ])

        # Get stats for Isolation Forest (or first available detector)
        detector = 'Isolation Forest' if 'Isolation Forest' in self.detector_stats else list(self.detector_stats.keys())[0]
        stats = self.detector_stats.get(detector, {})

        if stats.get('ground_truth_total', 0) > 0:
            tp = stats.get('true_positives', 0)
            fp = stats.get('false_positives', 0)
            fn = stats.get('false_negatives', 0)
            detected = stats.get('anomalies', 0)
            actual = stats.get('ground_truth_total', 0)

            # Calculate metrics
            precision = (tp / detected * 100) if detected > 0 else 0
            recall = (tp / actual * 100) if actual > 0 else 0

            return html.Div([
                html.Div([
                    html.Strong("Precision: "),
                    html.Span(f"{precision:.1f}%", style={'color': '#2ecc71' if precision > 70 else '#f39c12'})
                ], style={'marginBottom': '4px'}),
                html.Div([
                    html.Strong("Recall: "),
                    html.Span(f"{recall:.1f}%", style={'color': '#2ecc71' if recall > 70 else '#f39c12'})
                ])
            ])

        return html.Div()

    def _create_accuracy_section(self):
        """Create accuracy metrics section if ground truth data exists."""
        # Check if any detector has ground truth data
        has_ground_truth = any(
            self.detector_stats[d].get('ground_truth_total', 0) > 0
            for d in self.detector_stats
        )

        if not has_ground_truth:
            return html.Div()  # Empty div if no ground truth

        # Build accuracy table
        accuracy_rows = []
        for detector in sorted(self.detector_stats.keys()):
            stats = self.detector_stats[detector]
            if stats.get('ground_truth_total', 0) > 0:
                tp = stats.get('true_positives', 0)
                fp = stats.get('false_positives', 0)
                fn = stats.get('false_negatives', 0)
                detected = stats['anomalies']
                actual = stats['ground_truth_total']

                # Calculate proper metrics
                precision = (tp / detected * 100) if detected > 0 else 0
                recall = (tp / actual * 100) if actual > 0 else 0
                f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0

                # Determine color based on F1 score
                if f1 > 80:
                    metric_color = '#2ecc71'  # Green - great
                elif f1 > 60:
                    metric_color = '#f39c12'  # Orange - good
                else:
                    metric_color = '#e74c3c'  # Red - needs work

                accuracy_rows.append(
                    html.Div([
                        html.Strong(f"{detector}:", style={'display': 'block', 'marginBottom': '5px', 'fontSize': '15px'}),
                        html.Div([
                            html.Span(f"Precision: {precision:5.1f}% | ", style={'fontSize': '13px'}),
                            html.Span(f"Recall: {recall:5.1f}% | ", style={'fontSize': '13px'}),
                            html.Span(f"F1: {f1:5.1f}%", style={'fontSize': '13px', 'color': metric_color, 'fontWeight': 'bold'})
                        ], style={'marginBottom': '3px'}),
                        html.Div([
                            html.Span(f"TP={tp} FP={fp} FN={fn} ", style={'fontSize': '12px', 'color': '#7f8c8d'}),
                            html.Span(f"(Detected={detected} Actual={actual})", style={'fontSize': '12px', 'color': '#95a5a6'})
                        ])
                    ], style={'padding': '10px 0', 'borderBottom': '1px solid #ecf0f1'})
                )

        return html.Div([
            html.Br(),
            html.H4("ACCURACY METRICS (vs Ground Truth)", style={
                'borderBottom': '2px solid #e74c3c',
                'paddingBottom': '8px',
                'color': '#e74c3c'
            }),
            html.Br(),
            html.Div(accuracy_rows, style={'fontFamily': 'monospace'})
        ])

    def update_worker(self, worker_id: str, detector_type: str, tasks_completed: int):
        """Update worker information."""
        with self.lock:
            self.worker_tasks[worker_id] = tasks_completed
            self.worker_detectors[worker_id] = detector_type

    def set_dataset_info(self, name='UNSW-NB15', total_samples=0, num_features=0,
                         attack_ratio=0.0, tasks_assigned=0):
        """Set dataset information for display."""
        with self.lock:
            self.dataset_info['name'] = name
            self.dataset_info['total_samples'] = total_samples
            self.dataset_info['num_features'] = num_features
            self.dataset_info['attack_ratio'] = attack_ratio
            self.dataset_info['tasks_assigned'] = tasks_assigned

    def update_task_progress(self, tasks_completed):
        """Update task completion count."""
        with self.lock:
            self.dataset_info['tasks_completed'] = tasks_completed

    def add_result(self, worker_id: str, detector_type: str, anomaly_count: int,
                   total_points: int, processing_time: float, ground_truth: int = None):
        """Add a task result."""
        with self.lock:
            self.total_anomalies += anomaly_count
            self.total_points += total_points
            self.total_messages += 1

            # Update task progress
            self.dataset_info['tasks_completed'] = self.total_messages

            # Check if processing is complete
            tasks_assigned = self.dataset_info.get('tasks_assigned', 0)
            if tasks_assigned > 0 and self.total_messages >= tasks_assigned:
                self.processing_complete = True

            elapsed = time.time() - self.start_time
            self.anomalies_timeline.append((elapsed, self.total_anomalies))

            # Calculate instantaneous throughput (points processed in last window)
            current_time = time.time()
            time_delta = current_time - self.last_update_time
            if time_delta > 0:
                points_delta = self.total_points - self.last_total_points
                instantaneous_throughput = points_delta / time_delta
                self.throughput_timeline.append((elapsed, instantaneous_throughput))
                self.last_update_time = current_time
                self.last_total_points = self.total_points

            latency_ms = processing_time * 1000
            self.latencies.append(latency_ms)
            if self.latencies:
                avg_latency = sum(self.latencies) / len(self.latencies)
                self.latency_timeline.append((elapsed, avg_latency))

            self.detector_stats[detector_type]['tasks'] += 1
            self.detector_stats[detector_type]['anomalies'] += anomaly_count
            self.detector_stats[detector_type]['time'] += processing_time

            # Track accuracy metrics if ground truth provided
            if ground_truth is not None:
                self.detector_stats[detector_type]['ground_truth_total'] += ground_truth
                detected = anomaly_count
                actual = ground_truth

                # Calculate per-chunk accuracy rate
                if actual > 0:
                    chunk_rate = (detected / actual) * 100
                    self.detector_stats[detector_type]['accuracy_rates'].append(chunk_rate)

                # Track rough metrics for reference
                if detected > 0 and actual > 0:
                    self.detector_stats[detector_type]['true_positives'] += min(detected, actual)
                if detected > actual:
                    self.detector_stats[detector_type]['false_positives'] += (detected - actual)
                if actual > detected:
                    self.detector_stats[detector_type]['false_negatives'] += (actual - detected)

            self.recent_tasks.append((worker_id, time.time()))

    def run(self):
        """Start the dashboard server."""
        print(f"\n{'='*60}")
        print(f"WEB DASHBOARD STARTING")
        print(f"{'='*60}")
        print(f"Open your browser to: http://localhost:{self.port}")
        print(f"{'='*60}\n")

        self.app.run(debug=False, port=self.port, host='0.0.0.0')

    def run_in_background(self):
        """Run dashboard in background thread."""
        thread = threading.Thread(target=self.run, daemon=True)
        thread.start()
        time.sleep(2)  # Give server time to start
        return thread
