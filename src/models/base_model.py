"""Base model class for content performance prediction."""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any, Union
import logging
import hashlib
import hmac
import io
import joblib
import os
import inspect
from abc import ABC, abstractmethod
from sklearn.base import BaseEstimator
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

logger = logging.getLogger(__name__)

# joblib files are pickles: loading one runs whatever code its bytes carry.
DIGEST_SUFFIX = ".sha256"


class BaseModel(ABC, BaseEstimator):
    """Base class for all content performance prediction models."""
    
    def __init__(self, model_name: str, target_column: str, feature_columns: Optional[List[str]] = None):
        """
        Initialize base model.
        
        Args:
            model_name: Name of the model
            target_column: Target column for prediction
            feature_columns: List of feature columns
        """
        self.model_name = model_name
        self.target_column = target_column
        self.feature_columns = feature_columns or []
        self.model = None
        self.is_fitted = False
        self.metrics = {}
        self.feature_importance = {}
        # Categorical encoding state captured at fit time and reused at predict
        # time so a given string always maps to the same integer code.
        self._cat_categories: Dict[str, pd.Index] = {}
        
    @abstractmethod
    def _create_model(self) -> Any:
        """Create the underlying model instance."""
        pass
    
    def _clean_features(self, X: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        """
        Apply per-column type handling used identically at fit time and predict time.

        Numeric columns: fill missing values with median (fallback 0).
        Other columns: fill missing with 'missing', then encode as Categorical codes
        using a fixed category mapping learned at fit time.

        The category mapping for each non-numeric column is captured on ``self`` the
        first time the column is seen (``fit=True``) and reused on every subsequent
        call (``fit=False``). This keeps a given string mapped to the same integer
        code across train and predict — encoding it independently per call (the old
        behaviour) let the same value get a different code whenever the set of values
        present in the input changed. Values unseen at fit time encode to ``-1``,
        pandas' standard "not in categories" sentinel.

        Args:
            X: Feature DataFrame (a copy is made internally).
            fit: When True, learn and store each non-numeric column's categories on
                ``self._cat_categories``. When False, reuse the stored categories.

        Returns:
            Cleaned DataFrame ready for the underlying sklearn estimator.
        """
        X_clean = X.copy()
        for col in X_clean.columns:
            if X_clean[col].dtype in ['int64', 'float64']:
                # For numeric columns, fill missing values with median
                median_val = X_clean[col].median()
                if pd.isna(median_val):
                    median_val = 0
                X_clean[col] = X_clean[col].fillna(median_val)
            else:
                # For categorical/string columns, encode against a stable mapping.
                filled = X_clean[col].fillna('missing')
                if fit:
                    categories = pd.Categorical(filled)
                    self._cat_categories[col] = categories.categories
                    X_clean[col] = categories.codes
                else:
                    # Reuse the fitted categories so codes stay consistent. Fall back
                    # to per-call categories only if the column was never seen at fit
                    # time (e.g. a column absent from training).
                    categories = self._cat_categories.get(col)
                    X_clean[col] = pd.Categorical(filled, categories=categories).codes
        return X_clean

    def fit(self, X: pd.DataFrame, y: pd.Series) -> 'BaseModel':
        """
        Fit the model to the data.

        Args:
            X: Feature DataFrame
            y: Target Series

        Returns:
            Self
        """
        if self.model is None:
            self.model = self._create_model()

        # Ensure we have the right features
        if self.feature_columns:
            X = X[self.feature_columns]

        # Handle different column types — learn the categorical mapping here.
        X_clean = self._clean_features(X, fit=True)

        # Remove any rows with missing target values
        mask = ~y.isnull()
        X_clean = X_clean[mask]
        y_clean = y[mask]
        
        if len(X_clean) == 0:
            raise ValueError("No valid data after removing missing values")
        
        logger.info(f"Fitting {self.model_name} with {len(X_clean)} samples and {len(X_clean.columns)} features")
        
        try:
            self.model.fit(X_clean, y_clean)
            self.is_fitted = True
            logger.info(f"Successfully fitted {self.model_name}")
        except Exception as e:
            logger.error(f"Error fitting {self.model_name}: {e}")
            raise
        
        return self
    
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Make predictions.
        
        Args:
            X: Feature DataFrame
            
        Returns:
            Predictions array
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before making predictions")
        
        if self.feature_columns:
            X = X[self.feature_columns]

        # Handle different column types — reuse the categorical mapping learned at fit.
        X_clean = self._clean_features(X, fit=False)

        try:
            predictions = self.model.predict(X_clean)
            logger.info(f"Made predictions for {len(X_clean)} samples")
            return predictions
        except Exception as e:
            logger.error(f"Error making predictions: {e}")
            raise
    
    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
        """
        Evaluate the model.
        
        Args:
            X: Feature DataFrame
            y: Target Series
            
        Returns:
            Dictionary of evaluation metrics
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before evaluation")
        
        predictions = self.predict(X)
        
        # Calculate metrics
        mae = mean_absolute_error(y, predictions)
        mse = mean_squared_error(y, predictions)
        rmse = np.sqrt(mse)
        r2 = r2_score(y, predictions)
        
        self.metrics = {
            'mae': mae,
            'mse': mse,
            'rmse': rmse,
            'r2': r2
        }
        
        logger.info(f"Model evaluation - MAE: {mae:.4f}, RMSE: {rmse:.4f}, R²: {r2:.4f}")
        
        return self.metrics
    
    def get_feature_importance(self) -> Dict[str, float]:
        """
        Get feature importance if available.
        
        Returns:
            Dictionary of feature importance scores
        """
        if not self.is_fitted:
            return {}
        
        if hasattr(self.model, 'feature_importances_'):
            importance = self.model.feature_importances_
            features = self.feature_columns if self.feature_columns else [f'feature_{i}' for i in range(len(importance))]
            self.feature_importance = dict(zip(features, importance))
        elif hasattr(self.model, 'coef_'):
            coef = self.model.coef_
            features = self.feature_columns if self.feature_columns else [f'feature_{i}' for i in range(len(coef))]
            self.feature_importance = dict(zip(features, np.abs(coef)))
        else:
            self.feature_importance = {}
        
        return self.feature_importance
    
    def save_model(self, filepath: str) -> None:
        """
        Save the model to disk.
        
        Args:
            filepath: Path to save the model
        """
        if not self.is_fitted:
            raise ValueError("Model must be fitted before saving")
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        model_data = {
            'model_name': self.model_name,
            'target_column': self.target_column,
            'feature_columns': self.feature_columns,
            'model': self.model,
            'is_fitted': self.is_fitted,
            'metrics': self.metrics,
            'feature_importance': self.feature_importance,
            'cat_categories': self._cat_categories
        }

        buffer = io.BytesIO()
        joblib.dump(model_data, buffer)
        payload = buffer.getvalue()
        with open(filepath, "wb") as model_file:
            model_file.write(payload)
        # The digest sidecar lets ``load_model`` refuse a file that changed after training.
        with open(f"{filepath}{DIGEST_SUFFIX}", "w", encoding="utf-8") as digest_file:
            digest_file.write(hashlib.sha256(payload).hexdigest())
        logger.info(f"Model saved to {filepath}")
    
    @classmethod
    def load_model(cls, filepath: str) -> 'BaseModel':
        """
        Load a model from disk.
        
        Args:
            filepath: Path to the saved model
            
        Returns:
            Loaded model instance
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        digest_path = f"{filepath}{DIGEST_SUFFIX}"
        if not os.path.exists(digest_path):
            raise ValueError(
                f"No digest file at {digest_path}; refusing to load an unverified model. "
                "Retrain the model to write one."
            )
        with open(filepath, "rb") as model_file:
            payload = model_file.read()
        with open(digest_path, encoding="utf-8") as digest_file:
            expected = digest_file.read().strip()
        # Hash the exact bytes that are loaded below, so the file cannot change between check and load.
        if not hmac.compare_digest(hashlib.sha256(payload).hexdigest(), expected):
            raise ValueError(f"Digest mismatch for {filepath}; refusing to load a modified model")
        model_data = joblib.load(io.BytesIO(payload))
        
        model_name = model_data['model_name']
        target_column = model_data['target_column']
        feature_columns = model_data['feature_columns']

        # ``BaseModel`` is abstract, but the API startup path intentionally loads
        # through this base class. Resolve the concrete class from the saved
        # model_name when needed, while preserving subclass-specific calls used
        # by tests and direct callers.
        if cls is BaseModel:
            from .prediction_models import create_model

            instance = create_model(model_name, target_column, feature_columns)
        else:
            init_params = inspect.signature(cls.__init__).parameters
            model_name_param = init_params.get("model_name")
            if model_name_param and model_name_param.kind in (
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            ):
                instance = cls(
                    model_name=model_name,
                    target_column=target_column,
                    feature_columns=feature_columns,
                )
            else:
                instance = cls(
                    target_column=target_column,
                    feature_columns=feature_columns,
                )
        
        # Restore state
        instance.model = model_data['model']
        instance.is_fitted = model_data['is_fitted']
        instance.metrics = model_data['metrics']
        instance.feature_importance = model_data['feature_importance']
        # Restore categorical encoding mapping (absent in models saved before this
        # field existed → empty dict, matching the pre-fit default).
        instance._cat_categories = model_data.get('cat_categories', {})

        logger.info(f"Model loaded from {filepath}")
        return instance

    def get_model_summary(self) -> Dict[str, Any]:
        """
        Get a summary of the model.
        
        Returns:
            Dictionary with model summary
        """
        summary = {
            'model_name': self.model_name,
            'target_column': self.target_column,
            'feature_columns': self.feature_columns,
            'is_fitted': self.is_fitted,
            'metrics': self.metrics,
            'feature_importance': self.feature_importance
        }
        
        if hasattr(self.model, 'get_params'):
            summary['model_params'] = self.model.get_params()
        
        return summary
