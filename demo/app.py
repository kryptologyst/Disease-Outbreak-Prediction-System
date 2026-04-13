"""Streamlit demo application for disease outbreak prediction."""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import folium
from streamlit_folium import st_folium
import sys
import os
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from src.data.generator import OutbreakDataGenerator
from src.features.engineering import FeatureEngineer
from src.models.predictor import OutbreakPredictor
from src.eval.metrics import OutbreakEvaluator
from src.viz.plots import OutbreakVisualizer


def main():
    """Main Streamlit application."""
    st.set_page_config(
        page_title="Disease Outbreak Prediction System",
        page_icon="🦠",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    st.title("🦠 Disease Outbreak Prediction System")
    st.markdown("**Research & Education Demo** - Early warning system for public health officials")
    
    # Sidebar
    st.sidebar.header("Configuration")
    
    # Model selection
    model_options = ['logistic_regression', 'random_forest', 'xgboost', 'neural_network']
    selected_model = st.sidebar.selectbox("Select Model", model_options, index=2)
    
    # Risk thresholds
    st.sidebar.subheader("Risk Thresholds")
    low_threshold = st.sidebar.slider("Low Risk", 0.0, 0.5, 0.3, 0.05)
    medium_threshold = st.sidebar.slider("Medium Risk", 0.3, 0.7, 0.6, 0.05)
    high_threshold = st.sidebar.slider("High Risk", 0.6, 0.9, 0.8, 0.05)
    
    # Data generation parameters
    st.sidebar.subheader("Data Parameters")
    n_samples = st.sidebar.slider("Number of Regions", 100, 2000, 1000, 100)
    outbreak_rate = st.sidebar.slider("Expected Outbreak Rate", 0.05, 0.5, 0.2, 0.05)
    
    # Main content
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Data Overview", "🤖 Model Training", "📈 Predictions", 
        "🗺️ Geographic View", "📋 Model Comparison"
    ])
    
    with tab1:
        st.header("Data Overview")
        
        # Generate data
        with st.spinner("Generating synthetic outbreak data..."):
            generator = OutbreakDataGenerator()
            df = generator.generate_features()
            
            # Adjust outbreak rate if needed
            if df['outbreak'].mean() != outbreak_rate:
                # Simple adjustment for demo purposes
                df = generator.generate_features()
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Dataset Summary")
            st.metric("Total Regions", len(df))
            st.metric("Outbreak Rate", f"{df['outbreak'].mean():.1%}")
            st.metric("Average Case Rate", f"{df['recent_case_rate'].mean():.1f}")
            st.metric("Average Population Density", f"{df['population_density'].mean():.0f}")
        
        with col2:
            st.subheader("Feature Distributions")
            
            # Create feature distribution plot
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            if 'outbreak' in numeric_cols:
                numeric_cols.remove('outbreak')
            if 'region_id' in numeric_cols:
                numeric_cols.remove('region_id')
            
            selected_feature = st.selectbox("Select Feature", numeric_cols)
            
            fig = px.histogram(df, x=selected_feature, color='outbreak', 
                             title=f'Distribution of {selected_feature.replace("_", " ").title()}')
            st.plotly_chart(fig, use_container_width=True)
        
        # Feature correlation
        st.subheader("Feature Correlations")
        corr_matrix = df[numeric_cols].corr()
        fig = px.imshow(corr_matrix, text_auto=True, aspect="auto",
                       title="Feature Correlation Matrix")
        st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        st.header("Model Training")
        
        # Feature engineering
        with st.spinner("Engineering features..."):
            engineer = FeatureEngineer()
            df_eng = engineer.engineer_features(df)
            
            train_df, val_df, test_df = generator.split_data(df_eng)
            
            X_train, y_train = engineer.prepare_features(train_df)
            X_val, y_val = engineer.prepare_features(val_df)
            X_test, y_test = engineer.prepare_features(test_df)
            
            X_train_scaled = engineer.fit_transform(X_train)
            X_val_scaled = engineer.transform(X_val)
            X_test_scaled = engineer.transform(X_test)
        
        st.success(f"Features engineered: {X_train_scaled.shape[1]} features")
        
        # Train model
        if st.button("Train Model", type="primary"):
            with st.spinner(f"Training {selected_model}..."):
                predictor = OutbreakPredictor()
                
                if selected_model == 'logistic_regression':
                    results = predictor.train_logistic_regression(
                        X_train_scaled, y_train, X_val_scaled, y_val
                    )
                elif selected_model == 'random_forest':
                    results = predictor.train_random_forest(
                        X_train_scaled, y_train, X_val_scaled, y_val
                    )
                elif selected_model == 'xgboost':
                    results = predictor.train_xgboost(
                        X_train_scaled, y_train, X_val_scaled, y_val
                    )
                elif selected_model == 'neural_network':
                    results = predictor.train_neural_network(
                        X_train_scaled, y_train, X_val_scaled, y_val
                    )
                
                st.session_state['predictor'] = predictor
                st.session_state['results'] = results
                st.session_state['test_data'] = (X_test_scaled, y_test, test_df)
        
        # Display training results
        if 'results' in st.session_state:
            results = st.session_state['results']
            
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Validation Accuracy", f"{results['val_accuracy']:.3f}")
            with col2:
                st.metric("Validation F1-Score", f"{results['val_f1']:.3f}")
            with col3:
                st.metric("Validation ROC-AUC", f"{results['val_roc_auc']:.3f}")
            with col4:
                st.metric("Validation PR-AUC", f"{results['val_pr_auc']:.3f}")
            
            # Training history for neural network
            if 'training_history' in results:
                st.subheader("Training History")
                history = results['training_history']
                
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    y=history['train_losses'], mode='lines', name='Training Loss'
                ))
                fig.add_trace(go.Scatter(
                    y=history['val_losses'], mode='lines', name='Validation Loss'
                ))
                
                fig.update_layout(
                    title="Training and Validation Loss",
                    xaxis_title="Epoch",
                    yaxis_title="Loss"
                )
                
                st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        st.header("Predictions & Risk Assessment")
        
        if 'predictor' not in st.session_state:
            st.warning("Please train a model first in the 'Model Training' tab.")
        else:
            predictor = st.session_state['predictor']
            X_test_scaled, y_test, test_df = st.session_state['test_data']
            
            # Make predictions
            predictions, probabilities = predictor.predict(X_test_scaled, selected_model)
            
            # Risk level assignment
            risk_levels = []
            for prob in probabilities:
                if prob < low_threshold:
                    risk_levels.append('Low')
                elif prob < medium_threshold:
                    risk_levels.append('Medium')
                elif prob < high_threshold:
                    risk_levels.append('High')
                else:
                    risk_levels.append('Very High')
            
            # Add predictions to dataframe
            results_df = test_df.copy()
            results_df['prediction'] = predictions
            results_df['probability'] = probabilities
            results_df['risk_level'] = risk_levels
            
            # Summary metrics
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Test Accuracy", f"{np.mean(predictions == y_test):.3f}")
            with col2:
                st.metric("High Risk Regions", f"{sum(1 for r in risk_levels if r in ['High', 'Very High'])}")
            with col3:
                st.metric("Avg Risk Probability", f"{np.mean(probabilities):.3f}")
            with col4:
                st.metric("Outbreak Detection Rate", f"{np.mean(predictions[y_test == 1]):.3f}")
            
            # Risk distribution
            st.subheader("Risk Level Distribution")
            risk_counts = pd.Series(risk_levels).value_counts()
            
            fig = px.pie(values=risk_counts.values, names=risk_counts.index,
                        title="Distribution of Risk Levels",
                        color_discrete_map={
                            'Low': '#2E8B57',
                            'Medium': '#FFD700', 
                            'High': '#FF8C00',
                            'Very High': '#DC143C'
                        })
            st.plotly_chart(fig, use_container_width=True)
            
            # Detailed results table
            st.subheader("Detailed Results")
            
            # Filter options
            col1, col2 = st.columns(2)
            with col1:
                show_only_outbreaks = st.checkbox("Show only predicted outbreaks")
            with col2:
                min_probability = st.slider("Minimum probability", 0.0, 1.0, 0.0, 0.05)
            
            # Apply filters
            filtered_df = results_df[results_df['probability'] >= min_probability]
            if show_only_outbreaks:
                filtered_df = filtered_df[filtered_df['prediction'] == 1]
            
            st.dataframe(
                filtered_df[['region_id', 'recent_case_rate', 'population_density', 
                           'mobility_index', 'vaccination_rate', 'temp_anomaly',
                           'prediction', 'probability', 'risk_level']].round(3),
                use_container_width=True
            )
    
    with tab4:
        st.header("Geographic Risk Map")
        
        if 'predictor' not in st.session_state:
            st.warning("Please train a model first in the 'Model Training' tab.")
        else:
            predictor = st.session_state['predictor']
            X_test_scaled, y_test, test_df = st.session_state['test_data']
            
            # Make predictions
            predictions, probabilities = predictor.predict(X_test_scaled, selected_model)
            
            # Generate simulated coordinates
            np.random.seed(42)
            n_samples = len(test_df)
            latitudes = np.random.uniform(25.0, 49.0, n_samples)
            longitudes = np.random.uniform(-125.0, -66.0, n_samples)
            
            # Create map
            m = folium.Map(location=[39.8283, -98.5795], zoom_start=4)
            
            # Add markers
            for i in range(n_samples):
                prob = probabilities[i]
                if prob < low_threshold:
                    color = 'green'
                elif prob < medium_threshold:
                    color = 'yellow'
                elif prob < high_threshold:
                    color = 'orange'
                else:
                    color = 'red'
                
                popup_text = f"""
                <b>Region {i+1}</b><br>
                Risk Probability: {prob:.3f}<br>
                Prediction: {'Outbreak' if predictions[i] else 'No Outbreak'}<br>
                Actual: {'Outbreak' if y_test[i] else 'No Outbreak'}<br>
                Case Rate: {test_df.iloc[i]['recent_case_rate']:.1f}<br>
                Population Density: {test_df.iloc[i]['population_density']:.0f}<br>
                Vaccination Rate: {test_df.iloc[i]['vaccination_rate']:.2f}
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
            
            # Display map
            st_folium(m, width=700, height=500)
            
            # Legend
            st.markdown("""
            **Map Legend:**
            - 🟢 Green: Low Risk (< {:.1%})
            - 🟡 Yellow: Medium Risk ({:.1%} - {:.1%})
            - 🟠 Orange: High Risk ({:.1%} - {:.1%})
            - 🔴 Red: Very High Risk (> {:.1%})
            """.format(low_threshold, low_threshold, medium_threshold, 
                      medium_threshold, high_threshold, high_threshold))
    
    with tab5:
        st.header("Model Comparison")
        
        if 'predictor' not in st.session_state:
            st.warning("Please train a model first in the 'Model Training' tab.")
        else:
            predictor = st.session_state['predictor']
            X_test_scaled, y_test, test_df = st.session_state['test_data']
            
            # Train all models for comparison
            if st.button("Train All Models for Comparison", type="primary"):
                with st.spinner("Training all models..."):
                    X_train_scaled, y_train, X_val_scaled, y_val = st.session_state.get('train_data', (None, None, None, None))
                    
                    if X_train_scaled is not None:
                        all_results = predictor.train_all_models(X_train_scaled, y_train, X_val_scaled, y_val)
                        
                        # Evaluate on test set
                        evaluator = OutbreakEvaluator()
                        test_results = {}
                        
                        for model_name in all_results.keys():
                            pred, prob = predictor.predict(X_test_scaled, model_name)
                            test_results[model_name] = evaluator.evaluate_model(
                                y_test, pred, prob, model_name
                            )
                        
                        st.session_state['all_results'] = test_results
            
            # Display comparison
            if 'all_results' in st.session_state:
                all_results = st.session_state['all_results']
                
                # Create comparison table
                comparison_data = []
                for model_name, results in all_results.items():
                    metrics = results['basic_metrics']
                    comparison_data.append({
                        'Model': model_name.replace('_', ' ').title(),
                        'Accuracy': metrics['accuracy'],
                        'Precision': metrics['precision'],
                        'Recall': metrics['recall'],
                        'F1-Score': metrics['f1_score'],
                        'ROC-AUC': metrics['roc_auc'],
                        'PR-AUC': metrics['pr_auc']
                    })
                
                comparison_df = pd.DataFrame(comparison_data)
                comparison_df = comparison_df.sort_values('ROC-AUC', ascending=False)
                
                st.subheader("Model Performance Comparison")
                st.dataframe(comparison_df.round(4), use_container_width=True)
                
                # Performance visualization
                metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc', 'pr_auc']
                
                fig = make_subplots(
                    rows=2, cols=3,
                    subplot_titles=[m.replace('_', ' ').title() for m in metrics]
                )
                
                for i, metric in enumerate(metrics):
                    row = (i // 3) + 1
                    col = (i % 3) + 1
                    
                    values = [all_results[model]['basic_metrics'][metric] for model in all_results.keys()]
                    model_names = [model.replace('_', ' ').title() for model in all_results.keys()]
                    
                    fig.add_trace(
                        go.Bar(x=model_names, y=values, name=metric),
                        row=row, col=col
                    )
                
                fig.update_layout(height=600, showlegend=False)
                st.plotly_chart(fig, use_container_width=True)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    **Disclaimer:** This is a research and education demonstration. 
    Not intended for operational use in real-world public health decisions.
    """)
    st.markdown("**Author:** [kryptologyst](https://github.com/kryptologyst)")


if __name__ == "__main__":
    main()
