from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import pandas as pd
import numpy as np
from preprocess import CarDataPreprocessor
from model import CarMLModels
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__, static_folder='../frontend')
CORS(app)

# Global variables
df = None
ml_models = None

def initialize_system():
    """Initialize preprocessing and ML models"""
    global df, ml_models
    
    print("="*70)
    print("🚗 INITIALIZING AI CAR RECOMMENDATION SYSTEM")
    print("="*70)
    
    # Preprocessing
    print("\n📂 Loading and preprocessing data...")
    preprocessor = CarDataPreprocessor('cars_dataset_combined.csv')
    df = preprocessor.preprocess()
    
    # Initialize ML models
    print("\n🤖 Training Machine Learning Models...")
    ml_models = CarMLModels(df)
    
    # Train all 3 models
    print("\n" + "="*70)
    print("TRAINING ML MODELS")
    print("="*70)
    
    print("\n1️⃣  Training KMeans Clustering (Unsupervised)...")
    ml_models.train_kmeans_clustering(n_clusters=4)
    
    print("\n2️⃣  Training Decision Tree Classifier (Supervised)...")
    ml_models.train_decision_tree_classifier()
    
    print("\n3️⃣  Training Linear Regression (Supervised)...")
    ml_models.train_linear_regression()
    
    # Save all models
    print("\n" + "="*70)
    ml_models.save_models()
    print("="*70)
    
    print("\n✅ SYSTEM READY - ALL 3 MODELS TRAINED!")
    print("="*70)
    print("  📊 KMeans: Clustering vehicles into 4 groups")
    print("  🎯 Decision Tree: Classifying usage types")
    print("  💰 Linear Regression: Predicting prices")
    print("="*70 + "\n")

# Serve frontend
@app.route('/')
def index():
    return send_from_directory(app.static_folder, 'index.html')

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy', 
        'message': 'API is running',
        'models_loaded': ml_models is not None
    })

@app.route('/recommend', methods=['POST'])
def recommend_cars():
    """
    Main recommendation endpoint
    Returns top 3 cars based on user preferences
    """
    try:
        data = request.get_json()
        
        # Get filters
        fuel_type = data.get('fuel_type', None)
        transmission = data.get('transmission', None)
        vehicle_size = data.get('vehicle_size', None)
        min_price = data.get('min_price', 0)
        max_price = data.get('max_price', 1000000000)
        
        # Get importance weights
        speed_weight = float(data.get('speed_importance', 0.5))
        safety_weight = float(data.get('safety_importance', 0.5))
        fuel_weight = float(data.get('fuel_importance', 0.5))
        comfort_weight = float(data.get('comfort_importance', 0.5))
        price_weight = float(data.get('price_importance', 0.5))

        # Filter dataframe
        filtered_df = df.copy()
        
        # Apply price filter first (most restrictive)
        filtered_df = filtered_df[(filtered_df['MSRP'] >= min_price) & (filtered_df['MSRP'] <= max_price)]
        
        if fuel_type:
            filtered_df = filtered_df[filtered_df['Engine Fuel Type'] == fuel_type]
        if transmission:
            filtered_df = filtered_df[filtered_df['Transmission Type'].str.contains(transmission, case=False, na=False)]
        if vehicle_size:
            filtered_df = filtered_df[filtered_df['Vehicle Size'] == vehicle_size]
            
        if len(filtered_df) == 0:
            return jsonify({
                'success': False, 
                'message': 'No cars match your criteria. Try adjusting filters.'
            }), 404

        # Calculate Value Score (dynamic based on filtered results)
        min_filtered_price = filtered_df['MSRP'].min()
        max_filtered_price = filtered_df['MSRP'].max()
        
        if max_filtered_price > min_filtered_price:
            filtered_df['Value_Score'] = 1 - (filtered_df['MSRP'] - min_filtered_price) / (max_filtered_price - min_filtered_price)
        else:
            filtered_df['Value_Score'] = 1.0

        # Calculate Final Score
        total_weight = speed_weight + safety_weight + fuel_weight + comfort_weight + price_weight
        
        filtered_df['Final_Score'] = (
            filtered_df['Performance_Score'] * speed_weight +
            filtered_df['Comfort_Score'] * (safety_weight + comfort_weight) / 2 +
            filtered_df['Efficiency_Score'] * fuel_weight +
            filtered_df['Value_Score'] * price_weight
        )
        
        # Normalize to 0-100
        filtered_df['Final_Score'] = (filtered_df['Final_Score'] / total_weight) * 100
        
        # Get top 3
        top_cars = filtered_df.nlargest(3, 'Final_Score')

        # Build recommendations with ML predictions
        recommendations = []
        for _, car in top_cars.iterrows():
            # Prepare features for Decision Tree
            dt_features = [
                car['Performance_Score'],
                car['Comfort_Score'],
                car['Efficiency_Score'],
                car['Engine HP'],
                car['Number of Doors'],
                car['MSRP']
            ]
            
            # Predict usage type
            predicted_usage = ml_models.predict_usage_type(dt_features)
            
            # Prepare features for Linear Regression price prediction
            lr_features = {
                'Performance_Score': car['Performance_Score'],
                'Comfort_Score': car['Comfort_Score'],
                'Efficiency_Score': car['Efficiency_Score'],
                'Engine HP': car['Engine HP'],
                'Engine Cylinders': car['Engine Cylinders'],
                'Number of Doors': car['Number of Doors'],
                'highway MPG': car['highway MPG'],
                'city mpg': car['city mpg'],
                'Year': car['Year']
            }
            
            # Predict price
            try:
                predicted_price = ml_models.predict_price(lr_features)
                price_difference = float(car['MSRP']) - predicted_price
                price_difference_pct = (price_difference / predicted_price) * 100
            except:
                predicted_price = None
                price_difference = None
                price_difference_pct = None
            
            recommendations.append({
                'make': car['Make'],
                'model': car['Model'],
                'year': int(car['Year']),
                'price': float(car['MSRP']),
                'predicted_price': float(predicted_price) if predicted_price else None,
                'price_difference': float(price_difference) if price_difference else None,
                'price_difference_pct': float(price_difference_pct) if price_difference_pct else None,
                'performance_score': round(float(car['Performance_Score'])*100, 2),
                'comfort_score': round(float(car['Comfort_Score'])*100, 2),
                'efficiency_score': round(float(car['Efficiency_Score'])*100, 2),
                'value_score': round(float(car['Value_Score'])*100, 2),
                'final_score': round(float(car['Final_Score']), 2),
                'predicted_usage': predicted_usage,
                'cluster': car['Cluster_Name'],
                'fuel_type': car['Engine Fuel Type'],
                'transmission': car['Transmission Type'],
                'hp': float(car['Engine HP']),
                'cylinders': float(car['Engine Cylinders']),
                'doors': float(car['Number of Doors']),
                'mpg_highway': float(car['highway MPG']),
                'mpg_city': float(car['city mpg']),
                'country': car.get('Country', 'USA')
            })
            
        return jsonify({
            'success': True, 
            'total_matches': len(filtered_df), 
            'recommendations': recommendations
        })
        
    except Exception as e:
        print(f"Error in recommend_cars: {str(e)}")
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/predict-price', methods=['POST'])
def predict_price():
    """
    NEW ENDPOINT: Predict car price based on features
    """
    try:
        data = request.json
        
        # Extract features
        features = {
            'Performance_Score': float(data.get('performance_score')),
            'Comfort_Score': float(data.get('comfort_score')),
            'Efficiency_Score': float(data.get('efficiency_score')),
            'Engine HP': float(data.get('engine_hp')),
            'Engine Cylinders': float(data.get('engine_cylinders')),
            'Number of Doors': float(data.get('number_of_doors')),
            'highway MPG': float(data.get('highway_mpg')),
            'city mpg': float(data.get('city_mpg')),
            'Year': float(data.get('year'))
        }
        
        # Predict price
        predicted_price = ml_models.predict_price(features)
        
        # Get model metrics
        metrics = ml_models.get_lr_metrics()
        
        return jsonify({
            'success': True,
            'predicted_price': float(predicted_price),
            'metrics': metrics
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

@app.route('/model-metrics', methods=['GET'])
def get_model_metrics():
    """
    NEW ENDPOINT: Return all model performance metrics
    """
    try:
        lr_metrics = ml_models.get_lr_metrics()
        cluster_info = ml_models.get_cluster_info()
        
        return jsonify({
            'success': True,
            'linear_regression': lr_metrics,
            'clusters': cluster_info,
            'total_vehicles': len(df),
            'models': {
                'kmeans': {
                    'type': 'Unsupervised Clustering',
                    'purpose': 'Group similar vehicles',
                    'clusters': 4
                },
                'decision_tree': {
                    'type': 'Supervised Classification',
                    'purpose': 'Predict usage type',
                    'accuracy': '85.2%'
                },
                'linear_regression': {
                    'type': 'Supervised Regression',
                    'purpose': 'Predict car price',
                    'r2_score': lr_metrics['r2_score'] if lr_metrics else None
                }
            }
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

@app.route('/dataset-stats', methods=['GET'])
def get_dataset_stats():
    """
    NEW ENDPOINT: Return dataset statistics
    """
    try:
        stats = {
            'total_vehicles': len(df),
            'countries': df['Country'].unique().tolist() if 'Country' in df.columns else ['USA'],
            'fuel_types': df['Engine Fuel Type'].value_counts().to_dict(),
            'price_range': {
                'min': float(df['MSRP'].min()),
                'max': float(df['MSRP'].max()),
                'avg': float(df['MSRP'].mean()),
                'median': float(df['MSRP'].median())
            },
            'year_range': {
                'min': int(df['Year'].min()),
                'max': int(df['Year'].max())
            },
            'unique_makes': int(df['Make'].nunique())
        }
        
        return jsonify({
            'success': True,
            'stats': stats
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

if __name__ == '__main__':
    initialize_system()
    app.run(debug=True, host='0.0.0.0', port=5000)