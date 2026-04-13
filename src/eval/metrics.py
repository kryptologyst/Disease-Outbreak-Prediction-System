"""Evaluation and metrics for disease outbreak prediction."""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any, Optional
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, classification_report, roc_curve, precision_recall_curve,
    calibration_curve, brier_score_loss
)
from sklearn.calibration import CalibratedClassifierCV
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px


class OutbreakEvaluator:
    """Comprehensive evaluation for outbreak prediction models."""
    
    def __init__(self, risk_thresholds: Optional[Dict[str, float]] = None):
        """Initialize evaluator.
        
        Args:
            risk_thresholds: Dictionary of risk level thresholds.
        """
        self.risk_thresholds = risk_thresholds or {
            'low': 0.3,
            'medium': 0.6,
            'high': 0.8
        }
        self.results = {}
    
    def evaluate_model(self, y_true: np.ndarray, y_pred: np.ndarray, 
                      y_proba: np.ndarray, model_name: str) -> Dict[str, Any]:
        """Comprehensive model evaluation.
        
        Args:
            y_true: True labels.
            y_pred: Predicted labels.
            y_proba: Predicted probabilities.
            model_name: Name of the model.
            
        Returns:
            Dictionary of evaluation metrics.
        """
        results = {
            'model_name': model_name,
            'basic_metrics': self._calculate_basic_metrics(y_true, y_pred, y_proba),
            'confusion_matrix': confusion_matrix(y_true, y_pred),
            'classification_report': classification_report(y_true, y_pred, output_dict=True),
            'risk_analysis': self._analyze_risk_levels(y_proba),
            'calibration': self._analyze_calibration(y_true, y_proba)
        }
        
        self.results[model_name] = results
        return results
    
    def _calculate_basic_metrics(self, y_true: np.ndarray, y_pred: np.ndarray, 
                               y_proba: np.ndarray) -> Dict[str, float]:
        """Calculate basic classification metrics.
        
        Args:
            y_true: True labels.
            y_pred: Predicted labels.
            y_proba: Predicted probabilities.
            
        Returns:
            Dictionary of metrics.
        """
        from sklearn.metrics import (
            accuracy_score, precision_score, recall_score, f1_score,
            roc_auc_score, average_precision_score, brier_score_loss
        )
        
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1_score': f1_score(y_true, y_pred, zero_division=0),
            'roc_auc': roc_auc_score(y_true, y_proba),
            'pr_auc': average_precision_score(y_true, y_proba),
            'brier_score': brier_score_loss(y_true, y_proba)
        }
        
        return metrics
    
    def _analyze_risk_levels(self, y_proba: np.ndarray) -> Dict[str, Any]:
        """Analyze distribution of risk levels.
        
        Args:
            y_proba: Predicted probabilities.
            
        Returns:
            Risk level analysis.
        """
        risk_levels = []
        for prob in y_proba:
            if prob < self.risk_thresholds['low']:
                risk_levels.append('low')
            elif prob < self.risk_thresholds['medium']:
                risk_levels.append('medium')
            elif prob < self.risk_thresholds['high']:
                risk_levels.append('high')
            else:
                risk_levels.append('very_high')
        
        risk_counts = pd.Series(risk_levels).value_counts()
        risk_proportions = risk_counts / len(risk_levels)
        
        return {
            'risk_levels': risk_levels,
            'risk_counts': risk_counts.to_dict(),
            'risk_proportions': risk_proportions.to_dict()
        }
    
    def _analyze_calibration(self, y_true: np.ndarray, y_proba: np.ndarray) -> Dict[str, Any]:
        """Analyze probability calibration.
        
        Args:
            y_true: True labels.
            y_proba: Predicted probabilities.
            
        Returns:
            Calibration analysis.
        """
        fraction_of_positives, mean_predicted_value = calibration_curve(
            y_true, y_proba, n_bins=10
        )
        
        # Calculate Expected Calibration Error (ECE)
        bin_boundaries = np.linspace(0, 1, 11)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]
        
        ece = 0
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            in_bin = (y_proba > bin_lower) & (y_proba <= bin_upper)
            prop_in_bin = in_bin.mean()
            
            if prop_in_bin > 0:
                accuracy_in_bin = y_true[in_bin].mean()
                avg_confidence_in_bin = y_proba[in_bin].mean()
                ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
        
        return {
            'fraction_of_positives': fraction_of_positives,
            'mean_predicted_value': mean_predicted_value,
            'ece': ece
        }
    
    def create_leaderboard(self, results_dict: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
        """Create a model leaderboard.
        
        Args:
            results_dict: Dictionary of model results.
            
        Returns:
            Leaderboard DataFrame.
        """
        leaderboard_data = []
        
        for model_name, results in results_dict.items():
            metrics = results['basic_metrics']
            leaderboard_data.append({
                'Model': model_name,
                'Accuracy': metrics['accuracy'],
                'Precision': metrics['precision'],
                'Recall': metrics['recall'],
                'F1-Score': metrics['f1_score'],
                'ROC-AUC': metrics['roc_auc'],
                'PR-AUC': metrics['pr_auc'],
                'Brier Score': metrics['brier_score']
            })
        
        leaderboard = pd.DataFrame(leaderboard_data)
        leaderboard = leaderboard.sort_values('ROC-AUC', ascending=False)
        
        return leaderboard
    
    def plot_confusion_matrices(self, results_dict: Dict[str, Dict[str, Any]], 
                              save_path: Optional[str] = None) -> None:
        """Plot confusion matrices for all models.
        
        Args:
            results_dict: Dictionary of model results.
            save_path: Path to save the plot.
        """
        n_models = len(results_dict)
        fig, axes = plt.subplots(1, n_models, figsize=(5*n_models, 4))
        
        if n_models == 1:
            axes = [axes]
        
        for i, (model_name, results) in enumerate(results_dict.items()):
            cm = results['confusion_matrix']
            
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i])
            axes[i].set_title(f'{model_name}\nConfusion Matrix')
            axes[i].set_xlabel('Predicted')
            axes[i].set_ylabel('Actual')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_roc_curves(self, y_true: np.ndarray, y_proba_dict: Dict[str, np.ndarray],
                       save_path: Optional[str] = None) -> None:
        """Plot ROC curves for all models.
        
        Args:
            y_true: True labels.
            y_proba_dict: Dictionary of model probabilities.
            save_path: Path to save the plot.
        """
        fig = go.Figure()
        
        # Add diagonal line
        fig.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1],
            mode='lines',
            line=dict(dash='dash', color='gray'),
            name='Random Classifier',
            showlegend=True
        ))
        
        for model_name, y_proba in y_proba_dict.items():
            fpr, tpr, _ = roc_curve(y_true, y_proba)
            auc_score = roc_auc_score(y_true, y_proba)
            
            fig.add_trace(go.Scatter(
                x=fpr, y=tpr,
                mode='lines',
                name=f'{model_name} (AUC = {auc_score:.3f})',
                line=dict(width=2)
            ))
        
        fig.update_layout(
            title='ROC Curves Comparison',
            xaxis_title='False Positive Rate',
            yaxis_title='True Positive Rate',
            xaxis=dict(range=[0, 1]),
            yaxis=dict(range=[0, 1]),
            width=600,
            height=500
        )
        
        if save_path:
            fig.write_html(save_path)
        fig.show()
    
    def plot_precision_recall_curves(self, y_true: np.ndarray, y_proba_dict: Dict[str, np.ndarray],
                                   save_path: Optional[str] = None) -> None:
        """Plot precision-recall curves for all models.
        
        Args:
            y_true: True labels.
            y_proba_dict: Dictionary of model probabilities.
            save_path: Path to save the plot.
        """
        fig = go.Figure()
        
        for model_name, y_proba in y_proba_dict.items():
            precision, recall, _ = precision_recall_curve(y_true, y_proba)
            pr_auc = average_precision_score(y_true, y_proba)
            
            fig.add_trace(go.Scatter(
                x=recall, y=precision,
                mode='lines',
                name=f'{model_name} (PR-AUC = {pr_auc:.3f})',
                line=dict(width=2)
            ))
        
        fig.update_layout(
            title='Precision-Recall Curves Comparison',
            xaxis_title='Recall',
            yaxis_title='Precision',
            xaxis=dict(range=[0, 1]),
            yaxis=dict(range=[0, 1]),
            width=600,
            height=500
        )
        
        if save_path:
            fig.write_html(save_path)
        fig.show()
    
    def plot_calibration_curves(self, y_true: np.ndarray, y_proba_dict: Dict[str, np.ndarray],
                              save_path: Optional[str] = None) -> None:
        """Plot calibration curves for all models.
        
        Args:
            y_true: True labels.
            y_proba_dict: Dictionary of model probabilities.
            save_path: Path to save the plot.
        """
        fig = go.Figure()
        
        # Add perfect calibration line
        fig.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1],
            mode='lines',
            line=dict(dash='dash', color='gray'),
            name='Perfect Calibration',
            showlegend=True
        ))
        
        for model_name, y_proba in y_proba_dict.items():
            fraction_of_positives, mean_predicted_value = calibration_curve(
                y_true, y_proba, n_bins=10
            )
            
            fig.add_trace(go.Scatter(
                x=mean_predicted_value, y=fraction_of_positives,
                mode='lines+markers',
                name=f'{model_name}',
                line=dict(width=2)
            ))
        
        fig.update_layout(
            title='Calibration Curves Comparison',
            xaxis_title='Mean Predicted Probability',
            yaxis_title='Fraction of Positives',
            xaxis=dict(range=[0, 1]),
            yaxis=dict(range=[0, 1]),
            width=600,
            height=500
        )
        
        if save_path:
            fig.write_html(save_path)
        fig.show()
    
    def plot_risk_distribution(self, y_proba_dict: Dict[str, np.ndarray],
                             save_path: Optional[str] = None) -> None:
        """Plot risk level distributions for all models.
        
        Args:
            y_proba_dict: Dictionary of model probabilities.
            save_path: Path to save the plot.
        """
        fig = go.Figure()
        
        colors = ['green', 'yellow', 'orange', 'red']
        risk_levels = ['low', 'medium', 'high', 'very_high']
        
        for model_name, y_proba in y_proba_dict.items():
            risk_counts = []
            for prob in y_proba:
                if prob < self.risk_thresholds['low']:
                    risk_counts.append('low')
                elif prob < self.risk_thresholds['medium']:
                    risk_counts.append('medium')
                elif prob < self.risk_thresholds['high']:
                    risk_counts.append('high')
                else:
                    risk_counts.append('very_high')
            
            risk_series = pd.Series(risk_counts)
            counts = [risk_series.value_counts().get(level, 0) for level in risk_levels]
            
            fig.add_trace(go.Bar(
                x=risk_levels,
                y=counts,
                name=model_name,
                marker_color=colors
            ))
        
        fig.update_layout(
            title='Risk Level Distribution by Model',
            xaxis_title='Risk Level',
            yaxis_title='Count',
            barmode='group',
            width=800,
            height=500
        )
        
        if save_path:
            fig.write_html(save_path)
        fig.show()
    
    def generate_evaluation_report(self, results_dict: Dict[str, Dict[str, Any]],
                                 save_dir: str = "assets") -> None:
        """Generate comprehensive evaluation report.
        
        Args:
            results_dict: Dictionary of model results.
            save_dir: Directory to save plots and reports.
        """
        import os
        os.makedirs(save_dir, exist_ok=True)
        
        # Create leaderboard
        leaderboard = self.create_leaderboard(results_dict)
        leaderboard.to_csv(f"{save_dir}/model_leaderboard.csv", index=False)
        
        print("Model Leaderboard:")
        print("=" * 50)
        print(leaderboard.round(4))
        
        # Save plots
        self.plot_confusion_matrices(results_dict, f"{save_dir}/confusion_matrices.png")
        
        # Extract probabilities for plotting
        y_proba_dict = {}
        for model_name, results in results_dict.items():
            # This would need to be passed from the training results
            # For now, we'll skip the probability-based plots
            pass
        
        print(f"\nEvaluation report saved to {save_dir}/")


def main():
    """Test the evaluation module."""
    from ..data.generator import OutbreakDataGenerator
    from ..features.engineering import FeatureEngineer
    from ..models.predictor import OutbreakPredictor
    
    # Generate and prepare data
    generator = OutbreakDataGenerator()
    df = generator.generate_features()
    
    engineer = FeatureEngineer()
    df_eng = engineer.engineer_features(df)
    
    train_df, val_df, test_df = generator.split_data(df_eng)
    
    X_train, y_train = engineer.prepare_features(train_df)
    X_val, y_val = engineer.prepare_features(val_df)
    X_test, y_test = engineer.prepare_features(test_df)
    
    X_train_scaled = engineer.fit_transform(X_train)
    X_val_scaled = engineer.transform(X_val)
    X_test_scaled = engineer.transform(X_test)
    
    # Train models
    predictor = OutbreakPredictor()
    results = predictor.train_all_models(X_train_scaled, y_train, X_val_scaled, y_val)
    
    # Evaluate models
    evaluator = OutbreakEvaluator()
    
    # Test predictions
    test_results = {}
    for model_name in ['logistic_regression', 'random_forest', 'xgboost', 'neural_network']:
        predictions, probabilities = predictor.predict(X_test_scaled, model_name)
        test_results[model_name] = evaluator.evaluate_model(y_test, predictions, probabilities, model_name)
    
    # Generate report
    evaluator.generate_evaluation_report(test_results)


if __name__ == "__main__":
    main()
