import pickle
import os
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

class RegressionModel:
    def __init__(self):
        self.model = LinearRegression()
        self.is_fitted = False

    def fit(self, X, y):
        self.model.fit(X, y)
        self.is_fitted = True

    def predict(self, X):
        if not self.is_fitted:
            # Fallback as per spec: max_lane is at index 4
            max_lane = X[:, 4]
            return np.clip(max_lane * 1.5, 5, 40)
        return self.model.predict(X)

    def get_coefficients(self):
        return self.model.coef_ if self.is_fitted else None

    def get_intercept(self):
        return self.model.intercept_ if self.is_fitted else None

    def get_feature_importance(self):
        # In linear regression, coefficients can be seen as importance if features are scaled
        return self.get_coefficients()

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
            pickle.dump({'model': self.model, 'is_fitted': self.is_fitted}, f)

    def load_model(self, filepath):
        if os.path.exists(filepath):
            try:
                with open(filepath, 'rb') as f:
                    data = pickle.load(f)
                    model = data['model']
                    # Verify feature count to prevent shape mismatch crash on outdated models
                    if hasattr(model, "n_features_in_") and model.n_features_in_ != 6:
                        return False
                    self.model = model
                    self.is_fitted = data['is_fitted']
                    return True
            except Exception:
                pass
        return False
