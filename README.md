# Adaptive Traffic Signal Simulation

An AI-assisted traffic-signal simulator that adjusts green-light timing from live traffic density at a four-way intersection. The project uses `pygame` for the simulation and several machine-learning components to estimate congestion state, predict green duration, and learn from phase outcomes.

## Why This Project Matters

Fixed traffic signals waste time when one side of an intersection is empty while another side is congested. This simulator explores a smarter signal controller that observes the current lane queue, predicts a better green duration, and tracks whether the decision improved throughput.

Portfolio framing:

> Built an adaptive traffic signal simulation using machine learning and reinforcement learning concepts to optimize green-light duration, improve vehicle throughput, and support smart-city traffic control research.

## Features

- Four-way intersection simulation with cars, bikes, buses, trucks, and ambulances.
- Dynamic vehicle spawning, lane movement, stop-line behavior, and turning arcs.
- Rare ambulance spawning with emergency-priority signal selection.
- Balanced direction spawning by default, so all four roads receive comparable traffic.
- Adaptive green-light prediction based on live vehicle counts.
- Online learning from phase outcomes: throughput, leftover queue, and cross-lane waiting cost.
- Live dashboard showing model choice, priority mode, predicted green time, congestion state, queue sizes, waiting time, throughput, emergency vehicles, and reward/target feedback.
- Early phase release when the active lane clears while other lanes are waiting.
- Smart-city control center UI with satellite-style map rendering, vector traffic modules, and telemetry dashboards.
- Saved model support for regression, neural network, PCA, clustering, and Q-learning models.

## ML Architecture

The ML stack is intentionally split by responsibility:

- **Linear regression** predicts green duration from lane density and vehicle mix.
- **Neural network** approximates non-linear traffic patterns that simple regression may miss.
- **Clustering** identifies congestion states such as light, medium, and heavy traffic.
- **PCA** reduces traffic-state dimensionality for compact congestion analysis.
- **Q-learning concepts** adapt timing choices using rewards from traffic outcomes.

Current status: the project is best described as an **ML-assisted adaptive signal simulator**. It uses reinforcement-learning concepts, but it is not yet a full deep-RL traffic controller.

## How It Works

For each green phase, the simulator extracts a traffic state:

```python
[cars, bikes, buses, trucks, ambulances, total_vehicles, average_crossing_time]
```

The selected model predicts the next green-light duration. After the phase ends, the simulator measures:

- how many vehicles crossed,
- how many vehicles were still waiting,
- how much traffic was waiting in other directions.

That outcome becomes feedback for online model updates and reward calculation.

Ambulances are intentionally rare. When an ambulance is waiting, the signal scheduler prioritizes that direction at the next phase boundary and guarantees a minimum green window so emergency traffic has a better chance to clear.

The controller now calculates a reward for every model mode, not only Q-learning:

```text
reward = throughput - 0.5*leftover - 0.1*other_lane_waiting - 0.05*average_wait
```

## Run Locally

```bash
pip install -r requirements.txt
python ATT_Code/simulation_enhanced.py
```

The app opens a `pygame` window. The dashboard in the top-right corner shows the live adaptive-control metrics.

## Project Structure

```text
Traffic/
|-- README.md
|-- requirements.txt
|-- .gitignore
`-- ATT_Code/
    |-- simulation_enhanced.py
    |-- CHANGELOG.md
    |-- images/
    `-- models/
        |-- clustering.py
        |-- neural_network.py
        |-- pca_model.py
        |-- q_learning.py
        |-- regression.py
        `-- saved/
```

## Metrics To Highlight

For GitHub and LinkedIn impact, capture a short run and report:

- total vehicles crossed,
- throughput in vehicles per second,
- waiting vehicles by lane,
- average active waiting time,
- emergency vehicles waiting,
- predicted green time per phase,
- comparison against fixed-time signals.

Example LinkedIn line:

> Added a live adaptive-control dashboard to track throughput, congestion state, queue lengths, emergency waiting vehicles, and reward feedback in real time.

## Next Technical Upgrade

The next major step is to move from ML-assisted heuristics toward a real reinforcement-learning controller.

Suggested state representation:

```python
state = [
    lane_1_density,
    lane_2_density,
    lane_3_density,
    lane_4_density,
    waiting_time,
    emergency_presence
]
```

Suggested reward function:

```text
R = alpha*T - beta*W - gamma*C
```

Where:

- `T` = throughput,
- `W` = total waiting time,
- `C` = congestion penalty.

After that, the controller could be upgraded to SARSA, DQN, or PPO. That would shift the project from a simulation with ML-assisted timing into a stronger RL systems-engineering project.

## Demo Notes

The simulator uses balanced direction spawning by default:

```python
directionSpawnWeights = {'right': 25, 'down': 25, 'left': 25, 'up': 25}
```

For a rush-hour demo, increase one or two directions and explain that the scenario is intentionally imbalanced.
