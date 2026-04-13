"""Data generation and preprocessing for disease outbreak prediction."""

import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any
import yaml
from pathlib import Path


class OutbreakDataGenerator:
    """Generate synthetic disease outbreak data for research and education purposes."""
    
    def __init__(self, config_path: str = "configs/data.yaml"):
        """Initialize the data generator with configuration.
        
        Args:
            config_path: Path to the data configuration YAML file.
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Set random seed for reproducibility
        np.random.seed(self.config['data']['random_seed'])
    
    def generate_features(self) -> pd.DataFrame:
        """Generate synthetic outbreak features.
        
        Returns:
            DataFrame with features and labels for outbreak prediction.
        """
        n_samples = self.config['data']['n_samples']
        features_config = self.config['data']['features']
        
        # Generate features based on configuration
        data = {}
        
        # Recent case rate (cases per 10,000 people)
        data['recent_case_rate'] = np.random.normal(
            features_config['recent_case_rate']['mean'],
            features_config['recent_case_rate']['std'],
            n_samples
        )
        
        # Population density (people/km²)
        data['population_density'] = np.random.normal(
            features_config['population_density']['mean'],
            features_config['population_density']['std'],
            n_samples
        )
        
        # Mobility index (avg contacts/person/day)
        data['mobility_index'] = np.random.normal(
            features_config['mobility_index']['mean'],
            features_config['mobility_index']['std'],
            n_samples
        )
        
        # Vaccination rate (0-1 scale)
        data['vaccination_rate'] = np.random.uniform(
            features_config['vaccination_rate']['min'],
            features_config['vaccination_rate']['max'],
            n_samples
        )
        
        # Temperature anomaly (°C deviation from normal)
        data['temp_anomaly'] = np.random.normal(
            features_config['temp_anomaly']['mean'],
            features_config['temp_anomaly']['std'],
            n_samples
        )
        
        # Create DataFrame
        df = pd.DataFrame(data)
        
        # Generate outbreak labels based on thresholds
        df['outbreak'] = self._generate_outbreak_labels(df)
        
        # Add region IDs for tracking
        df['region_id'] = [f"region_{i:04d}" for i in range(n_samples)]
        
        return df
    
    def _generate_outbreak_labels(self, df: pd.DataFrame) -> np.ndarray:
        """Generate outbreak labels based on feature thresholds.
        
        Args:
            df: DataFrame with features.
            
        Returns:
            Binary array indicating outbreak (1) or no outbreak (0).
        """
        thresholds = self.config['data']['outbreak_thresholds']
        
        # Outbreak occurs when:
        # - High case rate AND high mobility AND low vaccination AND 
        #   (high density OR high temperature anomaly)
        outbreak_condition = (
            (df['recent_case_rate'] > thresholds['case_rate_threshold']) &
            (df['mobility_index'] > thresholds['mobility_threshold']) &
            (df['vaccination_rate'] < thresholds['vaccination_threshold']) &
            (
                (df['population_density'] > thresholds['density_threshold']) |
                (df['temp_anomaly'] > thresholds['temp_threshold'])
            )
        )
        
        return outbreak_condition.astype(int)
    
    def split_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Split data into train, validation, and test sets.
        
        Args:
            df: Full dataset.
            
        Returns:
            Tuple of (train_df, val_df, test_df).
        """
        from sklearn.model_selection import train_test_split
        
        # First split: train+val vs test
        train_val_df, test_df = train_test_split(
            df, 
            test_size=self.config['data']['test_size'],
            random_state=self.config['data']['random_seed'],
            stratify=df['outbreak']
        )
        
        # Second split: train vs val
        train_df, val_df = train_test_split(
            train_val_df,
            test_size=self.config['data']['validation_size'],
            random_state=self.config['data']['random_seed'],
            stratify=train_val_df['outbreak']
        )
        
        return train_df, val_df, test_df
    
    def save_data(self, df: pd.DataFrame, filepath: str) -> None:
        """Save data to CSV file.
        
        Args:
            df: DataFrame to save.
            filepath: Path to save the CSV file.
        """
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(filepath, index=False)
        print(f"Data saved to {filepath}")
    
    def load_data(self, filepath: str) -> pd.DataFrame:
        """Load data from CSV file.
        
        Args:
            filepath: Path to the CSV file.
            
        Returns:
            Loaded DataFrame.
        """
        return pd.read_csv(filepath)


def main():
    """Generate and save synthetic outbreak data."""
    generator = OutbreakDataGenerator()
    
    # Generate data
    df = generator.generate_features()
    
    # Print data summary
    print("Generated outbreak prediction dataset:")
    print(f"Total samples: {len(df)}")
    print(f"Outbreak rate: {df['outbreak'].mean():.2%}")
    print("\nFeature summary:")
    print(df.describe())
    
    # Split data
    train_df, val_df, test_df = generator.split_data(df)
    
    print(f"\nData splits:")
    print(f"Train: {len(train_df)} samples ({train_df['outbreak'].mean():.2%} outbreak)")
    print(f"Validation: {len(val_df)} samples ({val_df['outbreak'].mean():.2%} outbreak)")
    print(f"Test: {len(test_df)} samples ({test_df['outbreak'].mean():.2%} outbreak)")
    
    # Save data
    generator.save_data(df, "data/raw/outbreak_data.csv")
    generator.save_data(train_df, "data/processed/train_data.csv")
    generator.save_data(val_df, "data/processed/val_data.csv")
    generator.save_data(test_df, "data/processed/test_data.csv")


if __name__ == "__main__":
    main()
