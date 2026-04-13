"""Unit tests for disease outbreak prediction system."""

import pytest
import numpy as np
import pandas as pd
from unittest.mock import patch, MagicMock
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from src.data.generator import OutbreakDataGenerator
from src.features.engineering import FeatureEngineer
from src.models.predictor import OutbreakPredictor, OutbreakNeuralNetwork
from src.eval.metrics import OutbreakEvaluator


class TestOutbreakDataGenerator:
    """Test cases for data generator."""
    
    def test_init(self):
        """Test generator initialization."""
        generator = OutbreakDataGenerator()
        assert generator.config is not None
        assert 'data' in generator.config
    
    def test_generate_features(self):
        """Test feature generation."""
        generator = OutbreakDataGenerator()
        df = generator.generate_features()
        
        # Check DataFrame structure
        assert isinstance(df, pd.DataFrame)
        assert len(df) == generator.config['data']['n_samples']
        
        # Check required columns
        expected_cols = ['recent_case_rate', 'population_density', 'mobility_index',
                        'vaccination_rate', 'temp_anomaly', 'outbreak', 'region_id']
        for col in expected_cols:
            assert col in df.columns
        
        # Check data types
        assert df['outbreak'].dtype == int
        assert df['vaccination_rate'].min() >= 0
        assert df['vaccination_rate'].max() <= 1
    
    def test_outbreak_labels(self):
        """Test outbreak label generation."""
        generator = OutbreakDataGenerator()
        df = generator.generate_features()
        
        # Check outbreak rate is reasonable
        outbreak_rate = df['outbreak'].mean()
        assert 0 <= outbreak_rate <= 1
        
        # Check that outbreak regions have expected characteristics
        outbreak_regions = df[df['outbreak'] == 1]
        if len(outbreak_regions) > 0:
            thresholds = generator.config['data']['outbreak_thresholds']
            
            # Most outbreak regions should meet the criteria
            high_case_rate = outbreak_regions['recent_case_rate'] > thresholds['case_rate_threshold']
            high_mobility = outbreak_regions['mobility_index'] > thresholds['mobility_threshold']
            low_vax = outbreak_regions['vaccination_rate'] < thresholds['vaccination_threshold']
            
            assert high_case_rate.mean() > 0.8  # Most should meet criteria
            assert high_mobility.mean() > 0.8
            assert low_vax.mean() > 0.8
    
    def test_split_data(self):
        """Test data splitting."""
        generator = OutbreakDataGenerator()
        df = generator.generate_features()
        
        train_df, val_df, test_df = generator.split_data(df)
        
        # Check split sizes
        total_samples = len(df)
        expected_test = int(total_samples * generator.config['data']['test_size'])
        expected_val = int((total_samples - expected_test) * generator.config['data']['validation_size'])
        expected_train = total_samples - expected_test - expected_val
        
        assert len(train_df) == expected_train
        assert len(val_df) == expected_val
        assert len(test_df) == expected_test
        
        # Check stratification
        original_rate = df['outbreak'].mean()
        train_rate = train_df['outbreak'].mean()
        val_rate = val_df['outbreak'].mean()
        test_rate = test_df['outbreak'].mean()
        
        # Rates should be similar (within 10%)
        assert abs(train_rate - original_rate) < 0.1
        assert abs(val_rate - original_rate) < 0.1
        assert abs(test_rate - original_rate) < 0.1


class TestFeatureEngineer:
    """Test cases for feature engineering."""
    
    def test_init(self):
        """Test engineer initialization."""
        engineer = FeatureEngineer()
        assert engineer.scaler_type in ['standard', 'robust']
        assert not engineer.is_fitted
    
    def test_create_interaction_features(self):
        """Test interaction feature creation."""
        engineer = FeatureEngineer()
        
        # Create sample data
        df = pd.DataFrame({
            'recent_case_rate': [10, 20, 30],
            'population_density': [1000, 2000, 3000],
            'mobility_index': [1.0, 1.5, 2.0],
            'vaccination_rate': [0.3, 0.6, 0.9],
            'temp_anomaly': [0.1, 0.5, 0.9]
        })
        
        df_eng = engineer.create_interaction_features(df)
        
        # Check new features exist
        expected_new_features = ['density_mobility', 'case_mobility', 'vax_temp', 'density_temp']
        for feature in expected_new_features:
            assert feature in df_eng.columns
        
        # Check feature calculations
        assert df_eng['density_mobility'].iloc[0] == 1000 * 1.0
        assert df_eng['case_mobility'].iloc[0] == 10 * 1.0
    
    def test_create_risk_indicators(self):
        """Test risk indicator creation."""
        engineer = FeatureEngineer()
        
        df = pd.DataFrame({
            'recent_case_rate': [10, 20, 30],
            'population_density': [1000, 2000, 3000],
            'mobility_index': [1.0, 1.5, 2.0],
            'vaccination_rate': [0.3, 0.6, 0.9],
            'temp_anomaly': [0.1, 0.5, 0.9]
        })
        
        df_eng = engineer.create_risk_indicators(df)
        
        # Check risk indicators exist
        expected_indicators = ['transmission_risk', 'protection_level', 'vulnerability_index']
        for indicator in expected_indicators:
            assert indicator in df_eng.columns
        
        # Check that risk indicators are non-negative
        for indicator in expected_indicators:
            assert df_eng[indicator].min() >= 0
    
    def test_prepare_features(self):
        """Test feature preparation for modeling."""
        engineer = FeatureEngineer()
        
        df = pd.DataFrame({
            'recent_case_rate': [10, 20, 30],
            'population_density': [1000, 2000, 3000],
            'mobility_index': [1.0, 1.5, 2.0],
            'vaccination_rate': [0.3, 0.6, 0.9],
            'temp_anomaly': [0.1, 0.5, 0.9],
            'outbreak': [0, 1, 0],
            'region_id': ['r1', 'r2', 'r3']
        })
        
        X, y = engineer.prepare_features(df)
        
        # Check shapes
        assert X.shape[0] == len(df)
        assert X.shape[1] == 5  # 5 numeric features
        assert y.shape[0] == len(df)
        
        # Check feature names
        assert len(engineer.feature_names) == 5
        assert 'region_id' not in engineer.feature_names
        assert 'outbreak' not in engineer.feature_names
    
    def test_fit_transform(self):
        """Test scaler fitting and transformation."""
        engineer = FeatureEngineer()
        
        X = np.array([[1, 2], [3, 4], [5, 6]])
        X_scaled = engineer.fit_transform(X)
        
        # Check scaling
        assert engineer.is_fitted
        assert X_scaled.shape == X.shape
        
        # Check that scaling was applied (mean should be close to 0)
        assert abs(X_scaled.mean()) < 0.1


class TestOutbreakNeuralNetwork:
    """Test cases for neural network model."""
    
    def test_init(self):
        """Test neural network initialization."""
        model = OutbreakNeuralNetwork(
            input_size=5,
            hidden_sizes=[64, 32],
            output_size=1,
            dropout=0.2
        )
        
        assert model.input_size == 5
        assert model.hidden_sizes == [64, 32]
        assert model.output_size == 1
    
    def test_forward(self):
        """Test forward pass."""
        model = OutbreakNeuralNetwork(input_size=3, hidden_sizes=[10], output_size=1)
        
        # Create sample input
        x = torch.randn(2, 3)
        output = model(x)
        
        # Check output shape
        assert output.shape == (2, 1)
        
        # Check output range (should be between 0 and 1 due to sigmoid)
        assert output.min() >= 0
        assert output.max() <= 1


class TestOutbreakPredictor:
    """Test cases for main predictor class."""
    
    def test_init(self):
        """Test predictor initialization."""
        predictor = OutbreakPredictor()
        
        assert predictor.device is not None
        assert predictor.models == {}
        assert 'models' in predictor.config
    
    def test_train_logistic_regression(self):
        """Test logistic regression training."""
        predictor = OutbreakPredictor()
        
        # Create sample data
        X_train = np.random.randn(100, 5)
        y_train = np.random.randint(0, 2, 100)
        X_val = np.random.randn(20, 5)
        y_val = np.random.randint(0, 2, 20)
        
        results = predictor.train_logistic_regression(X_train, y_train, X_val, y_val)
        
        # Check results structure
        assert 'model_name' in results
        assert 'val_accuracy' in results
        assert 'val_f1' in results
        assert 'val_roc_auc' in results
        
        # Check model was saved
        assert 'logistic_regression' in predictor.models
    
    def test_predict(self):
        """Test prediction functionality."""
        predictor = OutbreakPredictor()
        
        # Train a simple model first
        X_train = np.random.randn(100, 5)
        y_train = np.random.randint(0, 2, 100)
        X_val = np.random.randn(20, 5)
        y_val = np.random.randint(0, 2, 20)
        
        predictor.train_logistic_regression(X_train, y_train, X_val, y_val)
        
        # Make predictions
        X_test = np.random.randn(10, 5)
        predictions, probabilities = predictor.predict(X_test, 'logistic_regression')
        
        # Check output shapes
        assert len(predictions) == 10
        assert len(probabilities) == 10
        
        # Check prediction values
        assert all(pred in [0, 1] for pred in predictions)
        assert all(0 <= prob <= 1 for prob in probabilities)


class TestOutbreakEvaluator:
    """Test cases for evaluation metrics."""
    
    def test_init(self):
        """Test evaluator initialization."""
        evaluator = OutbreakEvaluator()
        assert evaluator.risk_thresholds is not None
        assert 'low' in evaluator.risk_thresholds
    
    def test_evaluate_model(self):
        """Test model evaluation."""
        evaluator = OutbreakEvaluator()
        
        # Create sample data
        y_true = np.array([0, 1, 0, 1, 0])
        y_pred = np.array([0, 1, 1, 1, 0])
        y_proba = np.array([0.1, 0.8, 0.6, 0.9, 0.2])
        
        results = evaluator.evaluate_model(y_true, y_pred, y_proba, "test_model")
        
        # Check results structure
        assert 'model_name' in results
        assert 'basic_metrics' in results
        assert 'confusion_matrix' in results
        assert 'risk_analysis' in results
        
        # Check metrics
        metrics = results['basic_metrics']
        assert 'accuracy' in metrics
        assert 'precision' in metrics
        assert 'recall' in metrics
        assert 'f1_score' in metrics
        assert 'roc_auc' in metrics
    
    def test_create_leaderboard(self):
        """Test leaderboard creation."""
        evaluator = OutbreakEvaluator()
        
        # Create sample results
        results_dict = {
            'model1': {
                'basic_metrics': {
                    'accuracy': 0.8,
                    'precision': 0.75,
                    'recall': 0.7,
                    'f1_score': 0.72,
                    'roc_auc': 0.85,
                    'pr_auc': 0.8,
                    'brier_score': 0.15
                }
            },
            'model2': {
                'basic_metrics': {
                    'accuracy': 0.85,
                    'precision': 0.8,
                    'recall': 0.75,
                    'f1_score': 0.77,
                    'roc_auc': 0.9,
                    'pr_auc': 0.85,
                    'brier_score': 0.12
                }
            }
        }
        
        leaderboard = evaluator.create_leaderboard(results_dict)
        
        # Check leaderboard structure
        assert isinstance(leaderboard, pd.DataFrame)
        assert len(leaderboard) == 2
        assert 'Model' in leaderboard.columns
        assert 'ROC-AUC' in leaderboard.columns
        
        # Check sorting (should be by ROC-AUC descending)
        assert leaderboard.iloc[0]['ROC-AUC'] >= leaderboard.iloc[1]['ROC-AUC']


# Integration tests
class TestIntegration:
    """Integration tests for the full pipeline."""
    
    def test_full_pipeline(self):
        """Test the complete pipeline from data generation to evaluation."""
        # Generate data
        generator = OutbreakDataGenerator()
        df = generator.generate_features()
        
        # Engineer features
        engineer = FeatureEngineer()
        df_eng = engineer.engineer_features(df)
        
        # Split data
        train_df, val_df, test_df = generator.split_data(df_eng)
        
        # Prepare features
        X_train, y_train = engineer.prepare_features(train_df)
        X_val, y_val = engineer.prepare_features(val_df)
        X_test, y_test = engineer.prepare_features(test_df)
        
        # Scale features
        X_train_scaled = engineer.fit_transform(X_train)
        X_val_scaled = engineer.transform(X_val)
        X_test_scaled = engineer.transform(X_test)
        
        # Train model
        predictor = OutbreakPredictor()
        results = predictor.train_logistic_regression(
            X_train_scaled, y_train, X_val_scaled, y_val
        )
        
        # Make predictions
        predictions, probabilities = predictor.predict(X_test_scaled, 'logistic_regression')
        
        # Evaluate model
        evaluator = OutbreakEvaluator()
        eval_results = evaluator.evaluate_model(
            y_test, predictions, probabilities, "logistic_regression"
        )
        
        # Check that everything worked
        assert len(predictions) == len(y_test)
        assert len(probabilities) == len(y_test)
        assert 'basic_metrics' in eval_results
        assert eval_results['basic_metrics']['accuracy'] > 0


if __name__ == "__main__":
    pytest.main([__file__])
