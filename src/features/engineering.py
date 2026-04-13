"""Feature engineering for disease outbreak prediction."""

import numpy as np
import pandas as pd
from typing import List, Tuple, Optional
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.feature_selection import SelectKBest, f_classif


class FeatureEngineer:
    """Feature engineering for outbreak prediction models."""
    
    def __init__(self, scaler_type: str = "standard"):
        """Initialize feature engineer.
        
        Args:
            scaler_type: Type of scaler to use ('standard' or 'robust').
        """
        self.scaler_type = scaler_type
        self.scaler = StandardScaler() if scaler_type == "standard" else RobustScaler()
        self.feature_selector = None
        self.feature_names = None
        self.is_fitted = False
    
    def create_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create interaction features between variables.
        
        Args:
            df: Input DataFrame with features.
            
        Returns:
            DataFrame with additional interaction features.
        """
        df_eng = df.copy()
        
        # Population density × Mobility (crowding effect)
        df_eng['density_mobility'] = (
            df_eng['population_density'] * df_eng['mobility_index']
        )
        
        # Case rate × Mobility (transmission potential)
        df_eng['case_mobility'] = (
            df_eng['recent_case_rate'] * df_eng['mobility_index']
        )
        
        # Vaccination × Temperature anomaly (seasonal protection)
        df_eng['vax_temp'] = (
            df_eng['vaccination_rate'] * df_eng['temp_anomaly']
        )
        
        # Density × Temperature (urban heat island effect)
        df_eng['density_temp'] = (
            df_eng['population_density'] * df_eng['temp_anomaly']
        )
        
        return df_eng
    
    def create_polynomial_features(self, df: pd.DataFrame, degree: int = 2) -> pd.DataFrame:
        """Create polynomial features for non-linear relationships.
        
        Args:
            df: Input DataFrame with features.
            degree: Degree of polynomial features.
            
        Returns:
            DataFrame with polynomial features.
        """
        df_eng = df.copy()
        
        # Create squared terms for key features
        if degree >= 2:
            df_eng['case_rate_squared'] = df_eng['recent_case_rate'] ** 2
            df_eng['density_squared'] = df_eng['population_density'] ** 2
            df_eng['mobility_squared'] = df_eng['mobility_index'] ** 2
        
        return df_eng
    
    def create_risk_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create composite risk indicators.
        
        Args:
            df: Input DataFrame with features.
            
        Returns:
            DataFrame with risk indicator features.
        """
        df_eng = df.copy()
        
        # Transmission risk (case rate × mobility × density)
        df_eng['transmission_risk'] = (
            df_eng['recent_case_rate'] * 
            df_eng['mobility_index'] * 
            df_eng['population_density'] / 1000  # Normalize density
        )
        
        # Protection level (vaccination rate × (1 - temp anomaly))
        df_eng['protection_level'] = (
            df_eng['vaccination_rate'] * 
            (1 - np.abs(df_eng['temp_anomaly']))
        )
        
        # Vulnerability index (high density + low vaccination + high temp)
        df_eng['vulnerability_index'] = (
            (df_eng['population_density'] / df_eng['population_density'].max()) +
            (1 - df_eng['vaccination_rate']) +
            (df_eng['temp_anomaly'] / df_eng['temp_anomaly'].max())
        )
        
        return df_eng
    
    def create_categorical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create categorical features from continuous variables.
        
        Args:
            df: Input DataFrame with features.
            
        Returns:
            DataFrame with categorical features.
        """
        df_eng = df.copy()
        
        # Case rate categories
        df_eng['case_rate_level'] = pd.cut(
            df_eng['recent_case_rate'],
            bins=[0, 15, 25, 35, float('inf')],
            labels=['low', 'medium', 'high', 'very_high']
        )
        
        # Population density categories
        df_eng['density_level'] = pd.cut(
            df_eng['population_density'],
            bins=[0, 2000, 3500, 5000, float('inf')],
            labels=['rural', 'suburban', 'urban', 'metropolitan']
        )
        
        # Vaccination coverage categories
        df_eng['vax_coverage'] = pd.cut(
            df_eng['vaccination_rate'],
            bins=[0, 0.3, 0.6, 0.8, 1.0],
            labels=['low', 'medium', 'high', 'very_high']
        )
        
        return df_eng
    
    def engineer_features(self, df: pd.DataFrame, include_categorical: bool = True) -> pd.DataFrame:
        """Apply all feature engineering steps.
        
        Args:
            df: Input DataFrame with features.
            include_categorical: Whether to include categorical features.
            
        Returns:
            DataFrame with engineered features.
        """
        df_eng = df.copy()
        
        # Create interaction features
        df_eng = self.create_interaction_features(df_eng)
        
        # Create polynomial features
        df_eng = self.create_polynomial_features(df_eng)
        
        # Create risk indicators
        df_eng = self.create_risk_indicators(df_eng)
        
        # Create categorical features if requested
        if include_categorical:
            df_eng = self.create_categorical_features(df_eng)
        
        return df_eng
    
    def prepare_features(self, df: pd.DataFrame, target_col: str = 'outbreak') -> Tuple[np.ndarray, np.ndarray]:
        """Prepare features for model training.
        
        Args:
            df: Input DataFrame with features and target.
            target_col: Name of the target column.
            
        Returns:
            Tuple of (features, target) arrays.
        """
        # Select only numeric columns for modeling
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if target_col in numeric_cols:
            numeric_cols.remove(target_col)
        
        # Remove region_id if present
        if 'region_id' in numeric_cols:
            numeric_cols.remove('region_id')
        
        self.feature_names = numeric_cols
        
        X = df[numeric_cols].values
        y = df[target_col].values
        
        return X, y
    
    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Fit scaler and transform features.
        
        Args:
            X: Feature matrix.
            
        Returns:
            Scaled feature matrix.
        """
        X_scaled = self.scaler.fit_transform(X)
        self.is_fitted = True
        return X_scaled
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """Transform features using fitted scaler.
        
        Args:
            X: Feature matrix.
            
        Returns:
            Scaled feature matrix.
        """
        if not self.is_fitted:
            raise ValueError("Scaler must be fitted before transform")
        return self.scaler.transform(X)
    
    def select_features(self, X: np.ndarray, y: np.ndarray, k: int = 10) -> np.ndarray:
        """Select top k features using statistical tests.
        
        Args:
            X: Feature matrix.
            y: Target array.
            k: Number of features to select.
            
        Returns:
            Selected feature matrix.
        """
        self.feature_selector = SelectKBest(score_func=f_classif, k=k)
        X_selected = self.feature_selector.fit_transform(X, y)
        return X_selected
    
    def get_feature_names(self) -> List[str]:
        """Get feature names.
        
        Returns:
            List of feature names.
        """
        return self.feature_names
    
    def get_selected_feature_names(self) -> List[str]:
        """Get names of selected features.
        
        Returns:
            List of selected feature names.
        """
        if self.feature_selector is None:
            return self.feature_names
        
        selected_indices = self.feature_selector.get_support(indices=True)
        return [self.feature_names[i] for i in selected_indices]


def main():
    """Test feature engineering pipeline."""
    from .generator import OutbreakDataGenerator
    
    # Generate sample data
    generator = OutbreakDataGenerator()
    df = generator.generate_features()
    
    # Engineer features
    engineer = FeatureEngineer()
    df_eng = engineer.engineer_features(df)
    
    print("Original features:", df.shape[1])
    print("Engineered features:", df_eng.shape[1])
    print("\nNew features created:")
    new_features = set(df_eng.columns) - set(df.columns)
    for feature in sorted(new_features):
        print(f"  - {feature}")
    
    # Prepare features for modeling
    X, y = engineer.prepare_features(df_eng)
    X_scaled = engineer.fit_transform(X)
    
    print(f"\nPrepared features shape: {X_scaled.shape}")
    print(f"Target shape: {y.shape}")
    print(f"Outbreak rate: {y.mean():.2%}")


if __name__ == "__main__":
    main()
