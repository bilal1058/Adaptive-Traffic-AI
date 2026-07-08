import pickle
import os
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

class NeuralNetworkModel:
    def __init__(self, hidden_layers=(64, 32), activation='relu', max_iter=1000):
        self.model = MLPRegressor(hidden_layer_sizes=hidden_layers, activation=activation, max_iter=max_iter, early_stopping=True, warm_start=True, random_state=42)
        self.scaler = StandardScaler()
        self.is_fitted = False

    def fit(self, X, y):
        if not hasattr(self, 'scaler_fitted') or not self.scaler_fitted:
            X_scaled = self.scaler.fit_transform(X)
            self.scaler_fitted = True
        else:
            X_scaled = self.scaler.transform(X)
        self.model.fit(X_scaled, y)
        self.is_fitted = True

    def predict(self, X):
        if not self.is_fitted:
            # Fallback as per spec: max_lane is at index 4
            max_lane = X[:, 4]
            return np.clip(max_lane * 1.5, 5, 40)
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)

    def get_loss_curve(self):
        return self.model.loss_curve_ if self.is_fitted else []

    def get_n_iter(self):
        return self.model.n_iter_ if self.is_fitted else 0

    def evaluate_model(self, X, y):
        if not self.is_fitted:
            return {'mse': None, 'r2': None}
        predictions = self.predict(X)
        mse = mean_squared_error(y, predictions)
        r2 = r2_score(y, predictions)
        return {'mse': mse, 'r2': r2}

    def save_model(self, filepath):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'scaler': self.scaler,
                'is_fitted': self.is_fitted
            }, f)

    def load_model(self, filepath):
        if os.path.exists(filepath):
            try:
                with open(filepath, 'rb') as f:
                    data = pickle.load(f)
                    if isinstance(data, dict) and 'model' in data and 'scaler' in data:
                        model = data['model']
                        # Verify feature count to prevent shape mismatch crash on outdated models
                        if hasattr(model, "n_features_in_") and model.n_features_in_ != 6:
                            return False
                        self.model = model
                        self.scaler = data['scaler']
                        self.is_fitted = data['is_fitted']
                        self.scaler_fitted = True
                        return True
            except Exception as e:
                print(f"Error loading Neural Network model: {e}")
        return False
