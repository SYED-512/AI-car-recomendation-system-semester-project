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
    print("="*60)
    print("INITIALIZING AI CAR RECOMMENDATION SYSTEM")
    print("="*60)
    preprocessor = CarDataPreprocessor('cars_dataset.csv')
    df = preprocessor.preprocess()
    ml_models = CarMLModels(df)
    ml_models.train_kmeans_clustering(n_clusters=4)
    ml_models.train_decision_tree_classifier()
    ml_models.save_models()
    print("="*60)
    print("✓ SYSTEM READY")
    print("="*60)

# Serve frontend
@app.route('/')
def index():
    return send_from_directory(app.static_folder, 'index.html')

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({'status': 'healthy', 'message': 'API is running'})

@app.route('/recommend', methods=['POST'])
def recommend_cars():
    try:
        data = request.get_json()
        
        # Extract user preferences
        fuel_type = data.get('fuel_type', None)
        transmission = data.get('transmission', None)
        vehicle_size = data.get('vehicle_size', None)
        min_price = float(data.get('min_price', 0))
        max_price = float(data.get('max_price', 200000))
        
        # Extract importance weights
        speed_weight = float(data.get('speed_importance', 0.5))
        safety_weight = float(data.get('safety_importance', 0.5))
        fuel_weight = float(data.get('fuel_importance', 0.5))
        comfort_weight = float(data.get('comfort_importance', 0.5))
        price_weight = float(data.get('price_importance', 0.5))

        print(f"\n{'='*60}")
        print(f"NEW RECOMMENDATION REQUEST")
        print(f"{'='*60}")
        print(f"Price Range: ${min_price:,.0f} - ${max_price:,.0f}")
        print(f"Filters: Fuel={fuel_type or 'Any'}, Trans={transmission or 'Any'}, Size={vehicle_size or 'Any'}")
        print(f"Weights: Speed={speed_weight:.2f}, Safety={safety_weight:.2f}, Fuel={fuel_weight:.2f}, Comfort={comfort_weight:.2f}, Price={price_weight:.2f}")

        # Apply filters
        filtered_df = df.copy()
        
        # Price filter (MOST IMPORTANT)
        filtered_df = filtered_df[(filtered_df['MSRP'] >= min_price) & (filtered_df['MSRP'] <= max_price)]
        print(f"After price filter: {len(filtered_df)} cars")
        
        # Other filters
        if fuel_type:
            filtered_df = filtered_df[filtered_df['Engine Fuel Type'] == fuel_type]
            print(f"After fuel filter: {len(filtered_df)} cars")
            
        if transmission:
            filtered_df = filtered_df[filtered_df['Transmission Type'].str.contains(transmission, case=False, na=False)]
            print(f"After transmission filter: {len(filtered_df)} cars")
            
        if vehicle_size:
            filtered_df = filtered_df[filtered_df['Vehicle Size'] == vehicle_size]
            print(f"After size filter: {len(filtered_df)} cars")

        if len(filtered_df) == 0:
            print("❌ No cars match criteria")
            return jsonify({'success': False, 'message': 'No cars match your criteria'}), 404

        # Calculate Value Score (inverse of price, normalized)
        # Lower price = higher value score
        price_range = filtered_df['MSRP'].max() - filtered_df['MSRP'].min()
        if price_range > 0:
            filtered_df['Value_Score'] = 1 - ((filtered_df['MSRP'] - filtered_df['MSRP'].min()) / price_range)
        else:
            filtered_df['Value_Score'] = 0.5

        # Calculate Final Score with ALL factors including price
        total_weight = speed_weight + safety_weight + fuel_weight + comfort_weight + price_weight
        
        if total_weight == 0:
            total_weight = 1.0  # Prevent division by zero
        
        filtered_df['Final_Score'] = (
            filtered_df['Performance_Score'] * speed_weight +
            filtered_df['Comfort_Score'] * (safety_weight + comfort_weight) / 2 +
            filtered_df['Efficiency_Score'] * fuel_weight +
            filtered_df['Value_Score'] * price_weight
        ) / total_weight

        # Normalize to 0-100 scale
        filtered_df['Final_Score'] = (filtered_df['Final_Score'] / filtered_df['Final_Score'].max()) * 100
        
        # Get top 3 recommendations
        top_cars = filtered_df.nlargest(3, 'Final_Score')
        
        print(f"\n{'='*60}")
        print(f"TOP 3 RECOMMENDATIONS:")
        print(f"{'='*60}")

        recommendations = []
        for idx, (_, car) in enumerate(top_cars.iterrows(), 1):
            # Prepare features for ML prediction
            features = [
                car['Performance_Score'],
                car['Comfort_Score'],
                car['Efficiency_Score'],
                car['Engine HP'],
                car['Number of Doors'],
                car['MSRP']
            ]
            predicted_usage = ml_models.predict_usage_type(features)
            
            car_data = {
                'make': car['Make'],
                'model': car['Model'],
                'year': int(car['Year']),
                'price': float(car['MSRP']),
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
                'mpg_highway': float(car['highway MPG']),
                'mpg_city': float(car['city mpg'])
            }
            
            recommendations.append(car_data)
            
            print(f"{idx}. {car['Make']} {car['Model']} - ${car['MSRP']:,.0f} - Score: {car['Final_Score']:.2f}%")

        print(f"{'='*60}\n")
        
        return jsonify({
            'success': True, 
            'total_matches': len(filtered_df), 
            'recommendations': recommendations
        })
        
    except Exception as e:
        print(f"❌ ERROR: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/price-stats', methods=['GET'])
def get_price_stats():
    """Return price statistics for the dataset"""
    try:
        stats = {
            'min_price': float(df['MSRP'].min()),
            'max_price': float(df['MSRP'].max()),
            'avg_price': float(df['MSRP'].mean()),
            'median_price': float(df['MSRP'].median())
        }
        return jsonify({'success': True, 'stats': stats})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

if __name__ == '__main__':
    initialize_system()
    app.run(debug=True, host='0.0.0.0', port=5000)
