# Adaptive AI Traffic Control Center Simulation

An interactive, high-fidelity traffic signal simulation and control center utilizing a hybrid machine learning pipeline (Supervised Ensemble + Unsupervised Clustering + Reinforcement Learning) to optimize traffic light timing dynamically at a four-way intersection. 

Written in Python using `pygame`, the simulator runs a side-by-side comparison between standard **Fixed-Time Control** and the **AI Adaptive Control** system using identical vehicle spawning matrices to measure throughput, queue clearance, and waiting times.

---

## 🚦 System Architecture

The AI controller uses a **Hierarchical Decision Pipeline** to estimate, categorize, and refine signal durations based on live traffic features.

```
                  [ 6D Live Traffic Feature Vector ]
                                  │
                                  ▼
      ┌───────────────────────────┴───────────────────────────┐
      │ Layer 1: Supervised Ensemble (Ensemble Base green)    │
      │ ├─ Linear Regression (MLR)                            │
      │ └─ Neural Network (MLP)                               │
      └───────────────────────────┬───────────────────────────┘
                                  ▼
      ┌───────────────────────────┴───────────────────────────┐
      │ Layer 2: Unsupervised Clustering (Context State)      │
      │ └─ K-Means Clustering (Light, Medium, Heavy Traffic)  │
      └───────────────────────────┬───────────────────────────┘
                                  ▼
      ┌───────────────────────────┴───────────────────────────┐
      │ Layer 3: Reinforcement Learning (Refinement)          │
      │ └─ Epsilon-Greedy Q-Agent (Discrete Adjustment)       │
      └───────────────────────────┬───────────────────────────┘
                                  ▼
                      [ Final Green Duration ]
```

---

## 📊 Mathematical Formulation

### 1. Traffic State Feature Vector
For each green phase, the system extracts a $6$-dimensional feature vector $\mathbf{X}$ representing the bottleneck intersection properties:
$$\mathbf{X} = \begin{bmatrix} N_{\text{car}} & N_{\text{bike}} & N_{\text{bus}} & N_{\text{truck}} & M_{\text{lane}} & W_{\text{avg}} \end{bmatrix}$$
where:
* $N_{\text{type}}$ is the count of waiting vehicles of a specific type.
* $M_{\text{lane}}$ is the maximum queue count in any single lane of the active direction (representing the bottleneck queue).
* $W_{\text{avg}}$ is the average waiting time of vehicles in the active direction.

---

### 2. Layer 1: Supervised Ensemble
The base green prediction $G_{\text{hybrid}}$ is computed using a weighted average of Linear Regression ($G_{\text{mlr}}$) and a Multi-Layer Perceptron ($G_{\text{nn}}$). The weights are adjusted dynamically based on the recent moving average of prediction errors:

$$\bar{E}_{\text{mlr}} = \frac{1}{20} \sum_{i=t-19}^{t} |G_{\text{mlr}}^{(i)} - T^{(i)}|$$
$$\bar{E}_{\text{nn}} = \frac{1}{20} \sum_{i=t-19}^{t} |G_{\text{nn}}^{(i)} - T^{(i)}|$$

$$W_{\text{mlr}} = \frac{\frac{1}{\max(\bar{E}_{\text{mlr}}, 0.1)}}{\frac{1}{\max(\bar{E}_{\text{mlr}}, 0.1)} + \frac{1}{\max(\bar{E}_{\text{nn}}, 0.1)}}$$
$$W_{\text{nn}} = 1.0 - W_{\text{mlr}}$$

$$G_{\text{hybrid}} = \text{clip}(W_{\text{mlr}} \cdot G_{\text{mlr\_raw}} + W_{\text{nn}} \cdot G_{\text{nn\_raw}},\ 5,\ 60)$$

---

### 3. Layer 2 & 3: Contextual Reinforcement Learning
K-Means clustering categorizes the traffic state into light ($0$), medium ($1$), or heavy ($2$) congestion. The Q-learning agent uses the state space:
$$S = (G_{\text{hybrid\_bin}},\ \text{cluster},\ \text{direction\_idx})$$
where $G_{\text{hybrid\_bin}} = \min(\lfloor G_{\text{hybrid}} / 5 \rfloor, 12)$.

The agent selects an adjustment $a$ from the action space $A = \{-10, -5, -2, 0, +2, +5, +10\}$ to produce the final green time:
$$G_{\text{final}} = \text{clip}(G_{\text{hybrid}} + a,\ 5,\ 60)$$

#### Q-Table Update Rule (Temporal Difference)
$$Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha \left[ R_{t+1} + \gamma \max_{a} Q(S_{t+1}, a) - Q(S_t, A_t) \right]$$
* **Learning Rate ($\alpha$)**: $0.1$
* **Discount Factor ($\gamma$)**: $0.95$
* **Exploration ($\epsilon$)**: Starts at $0.3$ and decays by $\epsilon \leftarrow \max(0.05, \epsilon \cdot 0.995)$ each phase to stabilize policy.

---

### 4. Objective Reward Function
The reward $R$ is formulated to prioritize throughput while strictly penalizing leftover queues and starvation in idle directions:

$$R = \begin{cases} 
-0.3 \cdot t_{\text{elapsed}} & \text{if } Q_0 = 0 \\
4.0 \cdot C_{\text{ratio}} + P_{\text{starvation}} + B_{\text{efficiency}} - 0.08 \cdot N_{\text{others}} - 0.015 \cdot W_{\text{avg}} & \text{if } Q_0 > 0
\end{cases}$$

where:
* $Q_0$: Initial queue length at green start.
* $Q_{\text{leftover}}$: Vehicles remaining when green phase transitions to yellow.
* $C_{\text{ratio}}$: Clearance ratio, defined as $\frac{\text{Throughput}}{Q_0}$ (equals $1.0$ if fully cleared; set to $0.0$ if $Q_{\text{leftover}} > 0$).
* $P_{\text{starvation}}$: Stranded vehicle penalty, computed as $-8.0 \cdot \frac{Q_{\text{leftover}}}{Q_0}$.
* $B_{\text{efficiency}}$: Efficiency bonus to reward shorter phases and prevent redundant green extensions, defined as $\min(1.0, \frac{15.0}{t_{\text{elapsed}}})$ (active only if $Q_{\text{leftover}} = 0$).
* $N_{\text{others}}$: Sum of waiting vehicle counts in all other directions.

---

### 5. Early Release Control
If the queue for the active direction clears entirely ($current\_waiting == 0$) before the allocated green timer ($G_{\text{final}}$) expires, the controller triggers an early release to yellow. This transition requires a minimum safety green time to prevent flickering:
$$t_{\text{elapsed}} \ge 7 \text{ seconds}$$

---

## 💻 Running the Simulator

### Prerequisites
Install dependencies listed in the requirements file:
```bash
pip install -r requirements.txt
```

### Start Simulation
Launch the control center:
```bash
python ATT_Code/simulation_enhanced.py
```

---

## 📈 Comparison Mode Metrics

The simulator offers a **Side-by-Side Comparison Mode** which instantiates two identical environments with synchronized traffic generation. When you exit comparison mode by clicking **← Back**, a telemetry summary report displays:

* **Vehicles Crossed**: Cumulative vehicle throughput.
* **Average Wait Time**: Mean time vehicles spend at $0$ speed.
* **Throughput Rate**: Average vehicle flow per second.
* **Wait Time Improvement %**:
$$\text{Improvement} = \frac{\bar{W}_{\text{fixed}} - \bar{W}_{\text{adaptive}}}{\bar{W}_{\text{fixed}}} \times 100\%$$
* **Per-Direction Breakdown**: Detailed lane-by-lane performance telemetry.

---

## 📂 Project Directory Structure

```
Traffic/
├── README.md
├── requirements.txt
├── .gitignore
└── ATT_Code/
    ├── simulation_enhanced.py       # Main simulation loop & Pygame engine
    ├── CHANGELOG.md                 # Project version history
    ├── UI_LAYOUT_GUIDE.md           # UI design tokens and guidelines
    ├── images/                      # Road sprites & asset textures
    └── models/                      # ML architecture classes
        ├── clustering.py            # K-Means clustering wrapper
        ├── neural_network.py        # MLP Regressor wrapper
        ├── q_learning.py            # Temporal-Difference Q-Learning agent
        ├── regression.py            # Ridge/Linear regression model
        └── saved/                   # Persisted pickle weights (.pkl)
```
