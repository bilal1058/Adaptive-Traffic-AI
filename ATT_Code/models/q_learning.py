import numpy as np
import pickle
import os
from collections import defaultdict

class QLearningAgent:
    def __init__(self, learning_rate=0.1, discount_factor=0.95, epsilon=0.1):
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        # 7 actions = [-10, -5, -2, 0, 2, 5, 10]
        self.actions = [-10, -5, -2, 0, 2, 5, 10]
        self.q_table = defaultdict(lambda: np.array([0.0, 0.0, 0.0, 0.001, 0.0, 0.0, 0.0]))
        self.visit_counts = defaultdict(int)

    def _state_to_tuple(self, state):
        """Converts state tuple/list of (base_green, cluster, direction) to a discretized binned tuple."""
        if isinstance(state, np.ndarray):
            state_flat = state.astype(float).flatten()
        else:
            state_flat = [float(x) for x in state]
        
        base_green = state_flat[0]
        cluster = state_flat[1]
        direction = state_flat[2]
        
        base_green_bin = min(int(base_green) // 5, 12)
        cluster_bin = int(cluster)
        dir_bin = int(direction)
        
        return (base_green_bin, cluster_bin, dir_bin)

    def select_action(self, state):
        """Epsilon-greedy action selection with forced initial exploration."""
        state_tuple = self._state_to_tuple(state)
        self.visit_counts[state_tuple] += 1
        
        # Force systematic exploration for the first 14 visits (try each action twice)
        visits = self.visit_counts[state_tuple]
        if visits <= 14:
            return (visits - 1) % 7
            
        if np.random.random() < self.epsilon:
            return np.random.randint(7)  # Explore (7 actions)
        else:
            return np.argmax(self.q_table[state_tuple])  # Exploit

    def update_q_table(self, state, action, reward, next_state):
        """Standard Q-learning update: Q(s,a) += alpha * [r + gamma * max(Q(s',a')) - Q(s,a)]"""
        state_tuple = self._state_to_tuple(state)
        next_state_tuple = self._state_to_tuple(next_state)
        
        best_next_action = np.max(self.q_table[next_state_tuple])
        td_target = reward + self.gamma * best_next_action
        td_error = td_target - self.q_table[state_tuple][action]
        
        self.q_table[state_tuple][action] += self.lr * td_error
        # Decay exploration rate over time to stabilize policy
        self.epsilon = max(0.05, self.epsilon * 0.995)

    def save_model(self, filepath):
        """Saves Q-table using pickle."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump(dict(self.q_table), f)

    def load_model(self, filepath):
        """Loads Q-table from pickle, validating the action space dimension."""
        if os.path.exists(filepath):
            try:
                with open(filepath, 'rb') as f:
                    loaded_dict = pickle.load(f)
                    if isinstance(loaded_dict, dict):
                        # Verify the shape of Q-table arrays to prevent crash on mismatched action size
                        valid = True
                        for k, v in loaded_dict.items():
                            if len(v) != 7:
                                valid = False
                                break
                        if valid:
                            self.q_table = defaultdict(lambda: np.zeros(7), loaded_dict)
                            return True
                        else:
                            print("[Q-Learning] Saved Q-table has incompatible action space size (expected 7). Re-initializing.")
            except Exception as e:
                print(f"Error loading Q-learning model: {e}")
        return False

