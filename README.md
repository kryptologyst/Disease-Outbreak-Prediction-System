# Disease Outbreak Prediction System

A machine learning system for predicting disease outbreak risk in regions based on environmental, demographic, and health indicators. This project is designed for **research and educational purposes** to demonstrate the application of machine learning in public health.

## ⚠️ Important Notice

**This system is for research and education only. It is NOT intended for operational use in real-world public health decision-making.** Please read the [DISCLAIMER.md](DISCLAIMER.md) for important limitations and restrictions.

## Project Overview

This project simulates a disease outbreak prediction system that analyzes various factors to assess outbreak risk:

- **Environmental Factors**: Temperature anomalies, population density
- **Health Indicators**: Recent case rates, vaccination coverage
- **Social Factors**: Mobility patterns, contact rates
- **Risk Assessment**: Multi-level risk classification (Low, Medium, High, Very High)

## Project Structure

```
├── src/                    # Source code
│   ├── data/              # Data generation and processing
│   ├── features/          # Feature engineering
│   ├── models/            # Machine learning models
│   ├── eval/              # Evaluation metrics
│   └── viz/               # Visualization tools
├── configs/               # Configuration files
├── data/                  # Data storage
│   ├── raw/               # Raw data
│   ├── processed/         # Processed data
│   └── external/          # External data sources
├── scripts/               # Training and utility scripts
├── demo/                  # Streamlit demo application
├── tests/                 # Unit tests
├── assets/                # Generated outputs and visualizations
└── notebooks/             # Jupyter notebooks for exploration
```

## Quick Start

### Prerequisites

- Python 3.10 or higher
- pip or conda package manager

### Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/kryptologyst/Disease-Outbreak-Prediction-System.git
   cd Disease-Outbreak-Prediction-System
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Generate synthetic data**:
   ```bash
   python -m src.data.generator
   ```

4. **Train models**:
   ```bash
   python scripts/train.py --save-models --generate-plots
   ```

5. **Launch interactive demo**:
   ```bash
   streamlit run demo/app.py
   ```

## Data Schema

The system generates synthetic data with the following features:

| Feature | Description | Range/Type |
|---------|-------------|-----------|
| `recent_case_rate` | Cases per 10,000 people | Normal(20, 10) |
| `population_density` | People per km² | Normal(3000, 1000) |
| `mobility_index` | Average contacts per person/day | Normal(1.2, 0.4) |
| `vaccination_rate` | Proportion vaccinated | Uniform(0, 1) |
| `temp_anomaly` | Temperature deviation (°C) | Normal(0.5, 0.3) |
| `outbreak` | Binary outbreak indicator | 0 or 1 |

### Outbreak Criteria

An outbreak is predicted when ALL conditions are met:
- Recent case rate > 25 per 10,000 people
- Mobility index > 1.5 contacts/day
- Vaccination rate < 40%
- AND either:
  - Population density > 3,500 people/km²
  - Temperature anomaly > 0.6°C

## Models

The system includes multiple machine learning models:

### 1. Logistic Regression
- **Type**: Linear classifier
- **Use Case**: Baseline model, interpretable results
- **Configuration**: `liblinear` solver, L2 regularization

### 2. Random Forest
- **Type**: Ensemble of decision trees
- **Use Case**: Robust performance, feature importance
- **Configuration**: 100 trees, max depth 10

### 3. XGBoost
- **Type**: Gradient boosting
- **Use Case**: High performance, handles non-linear relationships
- **Configuration**: 100 estimators, learning rate 0.1

### 4. Neural Network
- **Type**: Multi-layer perceptron
- **Use Case**: Complex pattern recognition
- **Architecture**: 64 → 32 → 1 neurons, ReLU activation, dropout

## Evaluation Metrics

The system evaluates models using comprehensive metrics:

### Classification Metrics
- **Accuracy**: Overall correctness
- **Precision**: True positives / (True positives + False positives)
- **Recall**: True positives / (True positives + False negatives)
- **F1-Score**: Harmonic mean of precision and recall
- **ROC-AUC**: Area under ROC curve
- **PR-AUC**: Area under Precision-Recall curve
- **Brier Score**: Probability calibration quality

### Risk Assessment
- **Risk Levels**: Low (< 30%), Medium (30-60%), High (60-80%), Very High (> 80%)
- **Calibration**: Expected Calibration Error (ECE)
- **Confusion Matrix**: Detailed classification breakdown

## Visualizations

The system generates comprehensive visualizations:

### Data Analysis
- Feature distributions and correlations
- Outbreak patterns by feature categories
- Risk heatmaps for feature combinations

### Model Performance
- ROC and Precision-Recall curves
- Calibration curves
- Model comparison charts
- Confusion matrices

### Geographic Visualization
- Interactive risk maps with Folium
- Regional risk assessment
- Population exposure estimates

## Interactive Demo

The Streamlit demo provides an interactive interface:

### Features
- **Data Overview**: Explore synthetic dataset characteristics
- **Model Training**: Train and compare different models
- **Predictions**: View risk assessments and predictions
- **Geographic View**: Interactive risk maps
- **Model Comparison**: Side-by-side performance comparison

### Usage
```bash
streamlit run demo/app.py
```

Navigate through tabs to explore different aspects of the system.

## Configuration

### Data Configuration (`configs/data.yaml`)
- Dataset parameters (sample size, splits)
- Feature generation parameters
- Outbreak criteria thresholds

### Model Configuration (`configs/model.yaml`)
- Model hyperparameters
- Training settings
- Evaluation metrics
- Risk thresholds

### Example Configuration
```yaml
data:
  n_samples: 1000
  test_size: 0.2
  random_seed: 42

models:
  xgboost:
    n_estimators: 100
    max_depth: 6
    learning_rate: 0.1
```

## Usage Examples

### Basic Training
```python
from src.data.generator import OutbreakDataGenerator
from src.models.predictor import OutbreakPredictor

# Generate data
generator = OutbreakDataGenerator()
df = generator.generate_features()

# Train model
predictor = OutbreakPredictor()
results = predictor.train_xgboost(X_train, y_train, X_val, y_val)
```

### Making Predictions
```python
# Load trained model
predictor = OutbreakPredictor()
predictor.load_models("models/")

# Make predictions
predictions, probabilities = predictor.predict(X_test, "xgboost")
```

### Custom Feature Engineering
```python
from src.features.engineering import FeatureEngineer

engineer = FeatureEngineer()
df_eng = engineer.engineer_features(df)
X, y = engineer.prepare_features(df_eng)
```

## Testing

Run the test suite:

```bash
pytest tests/ -v
```

Run with coverage:

```bash
pytest tests/ --cov=src --cov-report=html
```

## Development

### Code Quality
- **Formatting**: Black for code formatting
- **Linting**: Ruff for code quality
- **Type Hints**: Full type annotation support
- **Documentation**: Google/NumPy docstring format

### Pre-commit Hooks
```bash
pip install pre-commit
pre-commit install
```

### Adding New Models
1. Implement model class in `src/models/`
2. Add configuration in `configs/model.yaml`
3. Update predictor class
4. Add tests in `tests/`

## Research Applications

This system demonstrates several research concepts:

### Machine Learning
- Multi-model ensemble approaches
- Feature engineering for tabular data
- Model evaluation and comparison
- Probability calibration

### Public Health
- Risk assessment methodologies
- Early warning system design
- Geographic information systems
- Epidemiological modeling

### Data Science
- Synthetic data generation
- Interactive visualization
- Model interpretability
- Performance benchmarking

## Educational Use Cases

### Academic Courses
- **Machine Learning**: Model comparison, evaluation metrics
- **Public Health**: Risk assessment, epidemiological concepts
- **Data Science**: End-to-end ML pipeline development
- **Visualization**: Interactive dashboards, geographic mapping

### Research Projects
- **Methodology Development**: New ML approaches for health data
- **Comparative Studies**: Model performance analysis
- **Feature Engineering**: Domain-specific feature creation
- **Evaluation Frameworks**: Comprehensive metric suites

## Contributing

This is an educational project. Contributions are welcome for:

- **New Models**: Additional ML algorithms
- **Visualizations**: Enhanced plotting capabilities
- **Documentation**: Improved explanations and examples
- **Tests**: Expanded test coverage
- **Features**: New functionality and capabilities

### Contribution Guidelines
1. Fork the repository
2. Create a feature branch
3. Make changes with tests
4. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## ⚠️ Disclaimer

**This system is for research and education purposes only. It is NOT intended for operational use in real-world public health decision-making.**

Please read the [DISCLAIMER.md](DISCLAIMER.md) for important limitations, restrictions, and ethical considerations.

## Author

**kryptologyst**  
GitHub: [https://github.com/kryptologyst](https://github.com/kryptologyst)

## Issues and Support

For questions, issues, or contributions:

- **GitHub Issues**: [https://github.com/kryptologyst/issues](https://github.com/kryptologyst/issues)
- **Educational Use**: This project is designed for learning and research
- **No Operational Support**: Not intended for production use

## Acknowledgments

- Public health research community
- Machine learning and data science practitioners
- Open source software contributors
- Educational institutions promoting data science in health

---

**Remember**: This is a research and education demonstration. Always consult qualified public health professionals for real-world health decisions.
# Disease-Outbreak-Prediction-System
