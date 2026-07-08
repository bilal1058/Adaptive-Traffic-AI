# Adaptive Traffic Signal Simulation

An interactive traffic signal simulator that dynamically adjusts green-light durations at a four-way intersection using a hybrid machine learning pipeline. 

The simulator features a side-by-side comparison screen that runs the standard **Fixed-Time Control** alongside the **AI Adaptive Control** using identical vehicle spawning matrices to measure throughput, queue clearance, and waiting times.

---

## 🚦 AI Decision Pipeline

The controller uses a three-layer pipeline to calculate the optimal green duration for each phase:

* **Layer 1: Supervised Ensemble**: Combines predictions from a **Linear Regression** model and a **Neural Network (MLP)**. The models adaptively weight their predictions based on recent estimation accuracy to produce a combined hybrid base time.
* **Layer 2: Unsupervised Clustering**: A **K-Means Clustering** model categorizes the current traffic congestion level into three states: **Light**, **Medium**, or **Heavy** traffic.
* **Layer 3: Reinforcement Learning (Q-Learning)**: A Q-learning agent uses the state (hybrid base time, congestion cluster, and direction) to choose a discrete time adjustment ($a \in \{-10, -5, -2, 0, +2, +5, +10\}$ seconds) to add to or subtract from the hybrid prediction.

---

## 📝 Reward & Learning Rules

### 1. Reward Function
The Q-learning agent is updated at the end of each phase using a reward that prioritizes clearing the active queue while penalizing starvation on other roads:

* **If queue is fully cleared**:
  $$\text{Reward} = 4.0 \cdot \text{Clearance Ratio} + \text{Efficiency Bonus} - 0.08 \cdot N_{\text{others}} - 0.015 \cdot W_{\text{avg}}$$
  *(Where Efficiency Bonus awards shorter green times, preventing the model from over-allocating green time).*

* **If queue is NOT fully cleared**:
  $$\text{Reward} = \text{Stranded Penalty} - 0.08 \cdot N_{\text{others}} - 0.015 \cdot W_{\text{avg}}$$
  *(Where Stranded Penalty is a severe penalty based on leftover vehicles, encouraging the agent to allocate enough time).*

### 2. Q-Learning Update
$$\text{New } Q(s, a) = Q(s, a) + 0.1 \cdot \left[ \text{Reward} + 0.95 \cdot \max Q(s', a') - Q(s, a) \right]$$

### 3. Early Release Control
If the queue of the active green direction clears entirely before the allocated green timer runs out, the signal transitions early to yellow. To maintain safety, a minimum green window of **7 seconds** is enforced before early release can trigger.

---

## 💻 Running the Simulator

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Launch
```bash
python ATT_Code/simulation_enhanced.py
```

---

## 📊 Side-by-Side Comparison

Click the **Comparison Mode** button to see both environments running simultaneously in real time. Clicking the **← Back** button will pause the simulation and open a results dialog highlighting:

* **Vehicles Crossed**: Total count of vehicles cleared.
* **Average Wait Time**: Mean waiting time per vehicle.
* **Throughput**: Vehicles crossed per second.
* **Performance Gain**: Percentage improvement in average wait time and vehicle throughput.
* **Per-Direction Breakdown**: Crossed counts and remaining queue lengths for each of the four directions (Right, Down, Left, Up).

---

## 📂 Project Structure

```
Traffic/
├── README.md
├── requirements.txt
├── .gitignore
└── ATT_Code/
    ├── simulation_enhanced.py       # Main simulation engine and UI
    ├── CHANGELOG.md                 # Version updates history
    ├── UI_LAYOUT_GUIDE.md           # UI design variables guide
    ├── images/                      # Sprites and asset folders
    └── models/                      # ML components
        ├── clustering.py            # K-Means clustering script
        ├── neural_network.py        # MLP Regressor script
        ├── q_learning.py            # TD Q-Learning script
        ├── regression.py            # Linear Regression script
        └── saved/                   # Saved training weights (.pkl)
```
<img width="846" height="428" alt="image" src="https://github.com/user-attachments/assets/9e836e8b-91e2-417f-a7cc-4672f3e29f4c" />

<img width="845" height="424" alt="image" src="https://github.com/user-attachments/assets/ee26218c-fe9c-4005-ab31-13b1e6672b3a" />

<img width="846" height="426" alt="image" src="https://github.com/user-attachments/assets/2de67022-9270-4dcc-bf5c-98d33491166c" />
