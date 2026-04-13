#!/usr/bin/env python3
"""Main training script for disease outbreak prediction."""

import argparse
import sys
from pathlib import Path
import yaml
import numpy as np
import pandas as pd

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.data.generator import OutbreakDataGenerator
from src.features.engineering import FeatureEngineer
from src.models.predictor import OutbreakPredictor
from src.eval.metrics import OutbreakEvaluator
from src.viz.plots import OutbreakVisualizer


def main():
    """Main training pipeline."""
    parser = argparse.ArgumentParser(description="Train disease outbreak prediction models")
    parser.add_argument("--config", type=str, default="configs/model.yaml",
                      help="Path to model configuration file")
    parser.add_argument("--data-config", type=str, default="configs/data.yaml",
                      help="Path to data configuration file")
    parser.add_argument("--output-dir", type=str, default="outputs",
                      help="Output directory for results")
    parser.add_argument("--models", nargs="+", 
                      choices=['logistic_regression', 'random_forest', 'xgboost', 'neural_network'],
                      default=['logistic_regression', 'random_forest', 'xgboost', 'neural_network'],
                      help="Models to train")
    parser.add_argument("--save-models", action="store_true",
                      help="Save trained models")
    parser.add_argument("--generate-plots", action="store_true",
                      help="Generate visualization plots")
    
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("🦠 Disease Outbreak Prediction Training Pipeline")
    print("=" * 50)
    
    # Step 1: Generate data
    print("\n1. Generating synthetic outbreak data...")
    generator = OutbreakDataGenerator(args.data_config)
    df = generator.generate_features()
    
    print(f"   Generated {len(df)} samples")
    print(f"   Outbreak rate: {df['outbreak'].mean():.2%}")
    
    # Save raw data
    generator.save_data(df, output_dir / "raw_data.csv")
    
    # Step 2: Feature engineering
    print("\n2. Engineering features...")
    engineer = FeatureEngineer()
    df_eng = engineer.engineer_features(df)
    
    print(f"   Original features: {df.shape[1]}")
    print(f"   Engineered features: {df_eng.shape[1]}")
    
    # Split data
    train_df, val_df, test_df = generator.split_data(df_eng)
    
    X_train, y_train = engineer.prepare_features(train_df)
    X_val, y_val = engineer.prepare_features(val_df)
    X_test, y_test = engineer.prepare_features(test_df)
    
    X_train_scaled = engineer.fit_transform(X_train)
    X_val_scaled = engineer.transform(X_val)
    X_test_scaled = engineer.transform(X_test)
    
    print(f"   Training set: {X_train_scaled.shape[0]} samples")
    print(f"   Validation set: {X_val_scaled.shape[0]} samples")
    print(f"   Test set: {X_test_scaled.shape[0]} samples")
    
    # Save processed data
    train_df.to_csv(output_dir / "train_data.csv", index=False)
    val_df.to_csv(output_dir / "val_data.csv", index=False)
    test_df.to_csv(output_dir / "test_data.csv", index=False)
    
    # Step 3: Train models
    print("\n3. Training models...")
    predictor = OutbreakPredictor(args.config)
    
    training_results = {}
    for model_name in args.models:
        print(f"   Training {model_name}...")
        
        if model_name == 'logistic_regression':
            results = predictor.train_logistic_regression(
                X_train_scaled, y_train, X_val_scaled, y_val
            )
        elif model_name == 'random_forest':
            results = predictor.train_random_forest(
                X_train_scaled, y_train, X_val_scaled, y_val
            )
        elif model_name == 'xgboost':
            results = predictor.train_xgboost(
                X_train_scaled, y_train, X_val_scaled, y_val
            )
        elif model_name == 'neural_network':
            results = predictor.train_neural_network(
                X_train_scaled, y_train, X_val_scaled, y_val
            )
        
        training_results[model_name] = results
        print(f"     Validation Accuracy: {results['val_accuracy']:.4f}")
        print(f"     Validation F1-Score: {results['val_f1']:.4f}")
        print(f"     Validation ROC-AUC: {results['val_roc_auc']:.4f}")
    
    # Step 4: Evaluate on test set
    print("\n4. Evaluating on test set...")
    evaluator = OutbreakEvaluator()
    
    test_results = {}
    predictions_dict = {}
    probabilities_dict = {}
    
    for model_name in args.models:
        predictions, probabilities = predictor.predict(X_test_scaled, model_name)
        
        test_results[model_name] = evaluator.evaluate_model(
            y_test, predictions, probabilities, model_name
        )
        
        predictions_dict[model_name] = predictions
        probabilities_dict[model_name] = probabilities
        
        print(f"   {model_name}:")
        print(f"     Test Accuracy: {test_results[model_name]['basic_metrics']['accuracy']:.4f}")
        print(f"     Test F1-Score: {test_results[model_name]['basic_metrics']['f1_score']:.4f}")
        print(f"     Test ROC-AUC: {test_results[model_name]['basic_metrics']['roc_auc']:.4f}")
    
    # Step 5: Generate leaderboard
    print("\n5. Generating model leaderboard...")
    leaderboard = evaluator.create_leaderboard(test_results)
    leaderboard.to_csv(output_dir / "model_leaderboard.csv", index=False)
    
    print("\nModel Leaderboard:")
    print("=" * 50)
    print(leaderboard.round(4))
    
    # Step 6: Save models
    if args.save_models:
        print("\n6. Saving trained models...")
        predictor.save_models(output_dir / "models")
    
    # Step 7: Generate visualizations
    if args.generate_plots:
        print("\n7. Generating visualizations...")
        visualizer = OutbreakVisualizer()
        
        # Create assets directory
        assets_dir = output_dir / "assets"
        assets_dir.mkdir(exist_ok=True)
        
        visualizer.generate_all_visualizations(
            test_df, test_results, predictions_dict, probabilities_dict,
            str(assets_dir)
        )
    
    # Step 8: Save results summary
    print("\n8. Saving results summary...")
    
    # Create summary
    summary = {
        'dataset_info': {
            'total_samples': len(df),
            'outbreak_rate': float(df['outbreak'].mean()),
            'n_features': X_train_scaled.shape[1],
            'train_samples': X_train_scaled.shape[0],
            'val_samples': X_val_scaled.shape[0],
            'test_samples': X_test_scaled.shape[0]
        },
        'model_performance': {
            model_name: {
                'test_accuracy': float(results['basic_metrics']['accuracy']),
                'test_f1': float(results['basic_metrics']['f1_score']),
                'test_roc_auc': float(results['basic_metrics']['roc_auc']),
                'test_pr_auc': float(results['basic_metrics']['pr_auc'])
            }
            for model_name, results in test_results.items()
        },
        'best_model': leaderboard.iloc[0]['Model'].lower().replace(' ', '_')
    }
    
    # Save summary
    with open(output_dir / "results_summary.yaml", 'w') as f:
        yaml.dump(summary, f, default_flow_style=False)
    
    print(f"\n✅ Training completed successfully!")
    print(f"📁 Results saved to: {output_dir}")
    print(f"🏆 Best model: {summary['best_model']}")
    
    # Print final recommendations
    print("\n📋 Recommendations:")
    best_model = summary['best_model']
    best_metrics = summary['model_performance'][best_model]
    
    print(f"   • Use {best_model} for predictions (ROC-AUC: {best_metrics['test_roc_auc']:.3f})")
    print(f"   • Monitor regions with probability > 0.6 for high-risk alerts")
    print(f"   • Consider ensemble methods for improved robustness")
    print(f"   • Validate predictions with domain experts before deployment")


if __name__ == "__main__":
    main()
