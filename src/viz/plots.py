"""Visualization tools for disease outbreak prediction."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import folium
from typing import Dict, List, Tuple, Optional, Any
import warnings
warnings.filterwarnings('ignore')


class OutbreakVisualizer:
    """Visualization tools for outbreak prediction analysis."""
    
    def __init__(self, style: str = "seaborn-v0_8"):
        """Initialize visualizer with style settings.
        
        Args:
            style: Matplotlib style to use.
        """
        plt.style.use(style)
        sns.set_palette("husl")
        
        # Set default colors for risk levels
        self.risk_colors = {
            'low': '#2E8B57',      # Sea Green
            'medium': '#FFD700',   # Gold
            'high': '#FF8C00',     # Dark Orange
            'very_high': '#DC143C' # Crimson
        }
    
    def plot_feature_distributions(self, df: pd.DataFrame, save_path: Optional[str] = None) -> None:
        """Plot distributions of all features.
        
        Args:
            df: DataFrame with features.
            save_path: Path to save the plot.
        """
        # Select numeric columns only
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if 'outbreak' in numeric_cols:
            numeric_cols.remove('outbreak')
        if 'region_id' in numeric_cols:
            numeric_cols.remove('region_id')
        
        n_features = len(numeric_cols)
        n_cols = 3
        n_rows = (n_features + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5*n_rows))
        axes = axes.flatten() if n_rows > 1 else [axes] if n_rows == 1 else axes
        
        for i, col in enumerate(numeric_cols):
            if i < len(axes):
                # Plot histogram
                axes[i].hist(df[col], bins=30, alpha=0.7, edgecolor='black')
                axes[i].set_title(f'Distribution of {col.replace("_", " ").title()}')
                axes[i].set_xlabel(col.replace("_", " ").title())
                axes[i].set_ylabel('Frequency')
                
                # Add mean line
                mean_val = df[col].mean()
                axes[i].axvline(mean_val, color='red', linestyle='--', 
                              label=f'Mean: {mean_val:.2f}')
                axes[i].legend()
        
        # Hide unused subplots
        for i in range(len(numeric_cols), len(axes)):
            axes[i].set_visible(False)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_feature_correlations(self, df: pd.DataFrame, save_path: Optional[str] = None) -> None:
        """Plot correlation matrix of features.
        
        Args:
            df: DataFrame with features.
            save_path: Path to save the plot.
        """
        # Select numeric columns only
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if 'region_id' in numeric_cols:
            numeric_cols.remove('region_id')
        
        corr_matrix = df[numeric_cols].corr()
        
        plt.figure(figsize=(12, 10))
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        
        sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='coolwarm', center=0,
                   square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
        
        plt.title('Feature Correlation Matrix', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_outbreak_by_features(self, df: pd.DataFrame, save_path: Optional[str] = None) -> None:
        """Plot outbreak distribution by feature categories.
        
        Args:
            df: DataFrame with features and outbreak labels.
            save_path: Path to save the plot.
        """
        # Select key features for analysis
        key_features = ['recent_case_rate', 'population_density', 'mobility_index', 
                       'vaccination_rate', 'temp_anomaly']
        
        n_features = len(key_features)
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()
        
        for i, feature in enumerate(key_features):
            if i < len(axes):
                # Create box plot
                sns.boxplot(data=df, x='outbreak', y=feature, ax=axes[i])
                axes[i].set_title(f'{feature.replace("_", " ").title()} by Outbreak Status')
                axes[i].set_xlabel('Outbreak (0=No, 1=Yes)')
                axes[i].set_ylabel(feature.replace("_", " ").title())
        
        # Hide unused subplot
        axes[-1].set_visible(False)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_risk_heatmap(self, df: pd.DataFrame, feature1: str, feature2: str,
                         save_path: Optional[str] = None) -> None:
        """Create risk heatmap based on two features.
        
        Args:
            df: DataFrame with features and outbreak labels.
            feature1: First feature for x-axis.
            feature2: Second feature for y-axis.
            save_path: Path to save the plot.
        """
        # Create bins for features
        df_binned = df.copy()
        df_binned[f'{feature1}_bin'] = pd.cut(df_binned[feature1], bins=10)
        df_binned[f'{feature2}_bin'] = pd.cut(df_binned[feature2], bins=10)
        
        # Calculate outbreak rate for each bin combination
        risk_heatmap = df_binned.groupby([f'{feature1}_bin', f'{feature2}_bin'])['outbreak'].mean().unstack()
        
        plt.figure(figsize=(12, 8))
        sns.heatmap(risk_heatmap, annot=True, fmt='.2f', cmap='Reds', 
                   cbar_kws={'label': 'Outbreak Rate'})
        
        plt.title(f'Outbreak Risk Heatmap: {feature1.replace("_", " ").title()} vs {feature2.replace("_", " ").title()}')
        plt.xlabel(feature2.replace("_", " ").title())
        plt.ylabel(feature1.replace("_", " ").title())
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_model_comparison(self, results_dict: Dict[str, Dict[str, Any]], 
                            save_path: Optional[str] = None) -> None:
        """Plot model performance comparison.
        
        Args:
            results_dict: Dictionary of model results.
            save_path: Path to save the plot.
        """
        metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc', 'pr_auc']
        
        # Prepare data for plotting
        model_names = list(results_dict.keys())
        metric_values = {metric: [] for metric in metrics}
        
        for model_name in model_names:
            basic_metrics = results_dict[model_name]['basic_metrics']
            for metric in metrics:
                metric_values[metric].append(basic_metrics[metric])
        
        # Create subplots
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()
        
        for i, metric in enumerate(metrics):
            bars = axes[i].bar(model_names, metric_values[metric])
            axes[i].set_title(f'{metric.replace("_", " ").title()}')
            axes[i].set_ylabel('Score')
            axes[i].tick_params(axis='x', rotation=45)
            
            # Add value labels on bars
            for bar, value in zip(bars, metric_values[metric]):
                axes[i].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                           f'{value:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def create_interactive_dashboard(self, df: pd.DataFrame, predictions: np.ndarray,
                                   probabilities: np.ndarray, model_name: str) -> go.Figure:
        """Create interactive dashboard for outbreak prediction.
        
        Args:
            df: DataFrame with features.
            predictions: Model predictions.
            probabilities: Model probabilities.
            model_name: Name of the model.
            
        Returns:
            Plotly figure object.
        """
        # Add predictions to dataframe
        df_viz = df.copy()
        df_viz['prediction'] = predictions
        df_viz['probability'] = probabilities
        
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Risk Distribution', 'Feature Importance', 
                          'Prediction Accuracy', 'Risk vs Actual'),
            specs=[[{"type": "bar"}, {"type": "bar"}],
                   [{"type": "scatter"}, {"type": "scatter"}]]
        )
        
        # Risk distribution
        risk_levels = ['low', 'medium', 'high', 'very_high']
        risk_counts = []
        for prob in probabilities:
            if prob < 0.3:
                risk_counts.append('low')
            elif prob < 0.6:
                risk_counts.append('medium')
            elif prob < 0.8:
                risk_counts.append('high')
            else:
                risk_counts.append('very_high')
        
        risk_series = pd.Series(risk_counts)
        counts = [risk_series.value_counts().get(level, 0) for level in risk_levels]
        
        fig.add_trace(
            go.Bar(x=risk_levels, y=counts, name='Risk Distribution',
                  marker_color=['green', 'yellow', 'orange', 'red']),
            row=1, col=1
        )
        
        # Feature importance (simplified - using correlation with outbreak)
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if 'outbreak' in numeric_cols:
            numeric_cols.remove('outbreak')
        if 'region_id' in numeric_cols:
            numeric_cols.remove('region_id')
        
        correlations = [abs(df[col].corr(df['outbreak'])) for col in numeric_cols]
        
        fig.add_trace(
            go.Bar(x=numeric_cols, y=correlations, name='Feature Importance'),
            row=1, col=2
        )
        
        # Prediction accuracy scatter
        fig.add_trace(
            go.Scatter(x=df['outbreak'], y=predictions, mode='markers',
                      name='Predictions', marker=dict(color='blue', opacity=0.6)),
            row=2, col=1
        )
        
        # Risk vs actual
        fig.add_trace(
            go.Scatter(x=df['outbreak'], y=probabilities, mode='markers',
                      name='Risk Probabilities', marker=dict(color='red', opacity=0.6)),
            row=2, col=2
        )
        
        fig.update_layout(
            title=f'Outbreak Prediction Dashboard - {model_name}',
            showlegend=False,
            height=800
        )
        
        return fig
    
    def create_geographic_map(self, df: pd.DataFrame, predictions: np.ndarray,
                            probabilities: np.ndarray, save_path: Optional[str] = None) -> folium.Map:
        """Create geographic map visualization (simulated coordinates).
        
        Args:
            df: DataFrame with features.
            predictions: Model predictions.
            probabilities: Model probabilities.
            save_path: Path to save the map.
            
        Returns:
            Folium map object.
        """
        # Generate simulated coordinates for demonstration
        np.random.seed(42)
        n_samples = len(df)
        
        # Simulate coordinates (in practice, these would come from real geographic data)
        latitudes = np.random.uniform(25.0, 49.0, n_samples)  # US latitude range
        longitudes = np.random.uniform(-125.0, -66.0, n_samples)  # US longitude range
        
        # Create map centered on US
        m = folium.Map(location=[39.8283, -98.5795], zoom_start=4)
        
        # Add markers for each region
        for i in range(n_samples):
            # Determine marker color based on risk level
            prob = probabilities[i]
            if prob < 0.3:
                color = 'green'
                risk_level = 'Low'
            elif prob < 0.6:
                color = 'yellow'
                risk_level = 'Medium'
            elif prob < 0.8:
                color = 'orange'
                risk_level = 'High'
            else:
                color = 'red'
                risk_level = 'Very High'
            
            # Create popup text
            popup_text = f"""
            <b>Region {i+1}</b><br>
            Risk Level: {risk_level}<br>
            Probability: {prob:.3f}<br>
            Prediction: {'Outbreak' if predictions[i] else 'No Outbreak'}<br>
            Case Rate: {df.iloc[i]['recent_case_rate']:.1f}<br>
            Population Density: {df.iloc[i]['population_density']:.0f}<br>
            Vaccination Rate: {df.iloc[i]['vaccination_rate']:.2f}
            """
            
            folium.CircleMarker(
                location=[latitudes[i], longitudes[i]],
                radius=8,
                popup=folium.Popup(popup_text, max_width=300),
                color='black',
                weight=1,
                fillColor=color,
                fillOpacity=0.7
            ).add_to(m)
        
        # Add legend
        legend_html = '''
        <div style="position: fixed; 
                    bottom: 50px; left: 50px; width: 200px; height: 120px; 
                    background-color: white; border:2px solid grey; z-index:9999; 
                    font-size:14px; padding: 10px">
        <p><b>Risk Level Legend</b></p>
        <p><i class="fa fa-circle" style="color:green"></i> Low Risk</p>
        <p><i class="fa fa-circle" style="color:yellow"></i> Medium Risk</p>
        <p><i class="fa fa-circle" style="color:orange"></i> High Risk</p>
        <p><i class="fa fa-circle" style="color:red"></i> Very High Risk</p>
        </div>
        '''
        m.get_root().html.add_child(folium.Element(legend_html))
        
        if save_path:
            m.save(save_path)
        
        return m
    
    def generate_all_visualizations(self, df: pd.DataFrame, results_dict: Dict[str, Dict[str, Any]],
                                   predictions_dict: Dict[str, np.ndarray],
                                   probabilities_dict: Dict[str, np.ndarray],
                                   save_dir: str = "assets") -> None:
        """Generate all visualizations and save them.
        
        Args:
            df: DataFrame with features.
            results_dict: Dictionary of model results.
            predictions_dict: Dictionary of model predictions.
            probabilities_dict: Dictionary of model probabilities.
            save_dir: Directory to save visualizations.
        """
        import os
        os.makedirs(save_dir, exist_ok=True)
        
        print("Generating visualizations...")
        
        # Feature analysis plots
        self.plot_feature_distributions(df, f"{save_dir}/feature_distributions.png")
        self.plot_feature_correlations(df, f"{save_dir}/feature_correlations.png")
        self.plot_outbreak_by_features(df, f"{save_dir}/outbreak_by_features.png")
        
        # Risk heatmaps
        self.plot_risk_heatmap(df, 'recent_case_rate', 'mobility_index', 
                              f"{save_dir}/risk_heatmap_cases_mobility.png")
        self.plot_risk_heatmap(df, 'population_density', 'vaccination_rate',
                              f"{save_dir}/risk_heatmap_density_vax.png")
        
        # Model comparison
        self.plot_model_comparison(results_dict, f"{save_dir}/model_comparison.png")
        
        # Interactive dashboards
        for model_name in predictions_dict.keys():
            fig = self.create_interactive_dashboard(
                df, predictions_dict[model_name], 
                probabilities_dict[model_name], model_name
            )
            fig.write_html(f"{save_dir}/dashboard_{model_name}.html")
        
        # Geographic maps
        for model_name in predictions_dict.keys():
            m = self.create_geographic_map(
                df, predictions_dict[model_name],
                probabilities_dict[model_name],
                f"{save_dir}/map_{model_name}.html"
            )
        
        print(f"All visualizations saved to {save_dir}/")


def main():
    """Test the visualization module."""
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
    
    # Generate predictions
    predictions_dict = {}
    probabilities_dict = {}
    
    for model_name in ['logistic_regression', 'random_forest', 'xgboost', 'neural_network']:
        pred, prob = predictor.predict(X_test_scaled, model_name)
        predictions_dict[model_name] = pred
        probabilities_dict[model_name] = prob
    
    # Create visualizations
    visualizer = OutbreakVisualizer()
    visualizer.generate_all_visualizations(
        test_df, results, predictions_dict, probabilities_dict
    )


if __name__ == "__main__":
    main()
