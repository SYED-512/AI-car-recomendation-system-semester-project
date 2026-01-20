import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    silhouette_score, 
    accuracy_score,
    r2_score,
    mean_absolute_error,
    mean_squared_error
)
from sklearn.preprocessing import MinMaxScaler
import joblib

class CarMLModels:
    """
    Enhanced ML Models with 3 algorithms:
    1. KMeans Clustering (Unsupervised) - Groups similar cars
    2. Decision Tree Classification (Supervised) - Predicts usage type
    3. Linear Regression (Supervised) - Predicts car price
    """
    
    def __init__(self, df):
        self.df = df
        self.kmeans_model = None
        self.dt_classifier = None
        self.lr_model = None
        self.lr_scaler = None
        self.lr_metrics = {}
        self.cluster_labels = {
            0: 'City Cars',
            1: 'Sports Cars',
            2: 'Family Cars',
            3: 'Mixed Use'
        }
        
    def train_kmeans_clustering(self, n_clusters=4):
        """
        KMeans Clustering - Unsupervised Learning
        Groups vehicles into 4 categories based on features
        """
        features = self.df[['Performance_Score', 'Comfort_Score', 'Efficiency_Score', 'MSRP']].copy()
        
        # Normalize MSRP to same scale as scores
        scaler = MinMaxScaler()
        features_scaled = scaler.fit_transform(features)
        
        # Train KMeans
        self.kmeans_model = KMeans(
            n_clusters=n_clusters,
            init='k-means++',
            n_init=10,
            max_iter=300,
            random_state=42
        )
        
        self.df['Cluster'] = self.kmeans_model.fit_predict(features_scaled)
        
        # Calculate silhouette score
        silhouette_avg = silhouette_score(features_scaled, self.df['Cluster'])
        print(f"✓ KMeans trained | Silhouette Score: {silhouette_avg:.3f}")
        
        # Assign meaningful labels
        self._assign_cluster_labels()
        
        return self.kmeans_model
    
    def _assign_cluster_labels(self):
        """Assign meaningful names to clusters based on their characteristics"""
        cluster_profiles = self.df.groupby('Cluster')[
            ['Performance_Score', 'Comfort_Score', 'Efficiency_Score']
        ].mean()
        
        labels = {}
        for cluster_id in cluster_profiles.index:
            perf = cluster_profiles.loc[cluster_id, 'Performance_Score']
            comfort = cluster_profiles.loc[cluster_id, 'Comfort_Score']
            efficiency = cluster_profiles.loc[cluster_id, 'Efficiency_Score']
            
            # Rule-based labeling
            if perf > 0.6 and comfort < 0.5:
                labels[cluster_id] = 'Sports Cars'
            elif efficiency > 0.6 and perf < 0.5:
                labels[cluster_id] = 'City Cars'
            elif comfort > 0.6 and efficiency < 0.5:
                labels[cluster_id] = 'Family Cars'
            else:
                labels[cluster_id] = 'Mixed Use'
        
        self.cluster_labels = labels
        self.df['Cluster_Name'] = self.df['Cluster'].map(self.cluster_labels)
    
    def train_decision_tree_classifier(self):
        """
        Decision Tree Classifier - Supervised Learning
        Predicts usage type: Sports, City, Family, or Mixed
        """
        # Create target labels
        self.df['Usage_Type'] = self._create_usage_labels()
        
        # Features for classification
        feature_cols = ['Performance_Score', 'Comfort_Score', 'Efficiency_Score', 
                       'Engine HP', 'Number of Doors', 'MSRP']
        X = self.df[feature_cols]
        y = self.df['Usage_Type']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Train Decision Tree
        self.dt_classifier = DecisionTreeClassifier(
            max_depth=6,
            min_samples_split=50,
            min_samples_leaf=20,
            random_state=42
        )
        
        self.dt_classifier.fit(X_train, y_train)
        
        # Evaluate
        y_pred = self.dt_classifier.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print(f"✓ Decision Tree trained | Accuracy: {accuracy:.3f}")
        
        return self.dt_classifier
    
    def train_linear_regression(self):
        """
        Linear Regression - Supervised Learning
        Predicts car price based on features
        """
        print("\n🔵 Training Linear Regression for Price Prediction...")
        
        # Select features for price prediction
        feature_cols = [
            'Performance_Score',
            'Comfort_Score', 
            'Efficiency_Score',
            'Engine HP',
            'Engine Cylinders',
            'Number of Doors',
            'highway MPG',
            'city mpg',
            'Year'
        ]
        
        # Remove rows with missing values
        df_clean = self.df[feature_cols + ['MSRP']].dropna()
        
        X = df_clean[feature_cols]
        y = df_clean['MSRP']
        
        # Split into train and test sets
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Scale features
        self.lr_scaler = MinMaxScaler()
        X_train_scaled = self.lr_scaler.fit_transform(X_train)
        X_test_scaled = self.lr_scaler.transform(X_test)
        
        # Train Linear Regression
        self.lr_model = LinearRegression()
        self.lr_model.fit(X_train_scaled, y_train)
        
        # Make predictions on test set
        y_pred = self.lr_model.predict(X_test_scaled)
        
        # Calculate accuracy metrics
        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100
        
        print(f"✓ Linear Regression trained")
        print(f"  • R² Score: {r2:.3f} (explains {r2*100:.1f}% of price variance)")
        print(f"  • MAE: ${mae:,.0f} (avg error)")
        print(f"  • RMSE: ${rmse:,.0f} (root mean squared error)")
        print(f"  • MAPE: {mape:.2f}% (avg percentage error)")
        
        # Store metrics
        self.lr_metrics = {
            'r2_score': float(r2),
            'mae': float(mae),
            'rmse': float(rmse),
            'mape': float(mape),
            'train_size': len(X_train),
            'test_size': len(X_test)
        }
        
        # Display feature importance
        self._display_feature_importance(feature_cols)
        
        return self.lr_model
    
    def _display_feature_importance(self, feature_cols):
        """Display which features most influence price predictions"""
        print("\n  📊 Feature Importance (top 5 influencing price):")
        
        # Get absolute coefficients
        coef_df = pd.DataFrame({
            'Feature': feature_cols,
            'Coefficient': self.lr_model.coef_,
            'Abs_Coefficient': np.abs(self.lr_model.coef_)
        })
        
        # Sort by absolute value
        coef_df = coef_df.sort_values('Abs_Coefficient', ascending=False)
        
        for idx, row in coef_df.head(5).iterrows():
            direction = "↑ increases" if row['Coefficient'] > 0 else "↓ decreases"
            print(f"     {row['Feature']:20} {direction:12} price (coef: {row['Coefficient']:>10,.0f})")
    
    def predict_price(self, car_features):
        """
        Predict price for a car given its features
        
        Args:
            car_features: dict or DataFrame with feature values
        
        Returns:
            predicted_price: float
        """
        if self.lr_model is None:
            raise ValueError("Linear Regression model not trained yet!")
        
        # Expected features
        feature_cols = [
            'Performance_Score', 'Comfort_Score', 'Efficiency_Score',
            'Engine HP', 'Engine Cylinders', 'Number of Doors',
            'highway MPG', 'city mpg', 'Year'
        ]
        
        # Convert to DataFrame if dict
        if isinstance(car_features, dict):
            car_features = pd.DataFrame([car_features])
        
        # Ensure correct column order
        X = car_features[feature_cols]
        
        # Scale features
        X_scaled = self.lr_scaler.transform(X)
        
        # Predict
        predicted_price = self.lr_model.predict(X_scaled)[0]
        
        return predicted_price
    
    def _create_usage_labels(self):
        """Create ground truth labels for classification training"""
        labels = []
        
        for _, row in self.df.iterrows():
            perf = row['Performance_Score']
            comfort = row['Comfort_Score']
            efficiency = row['Efficiency_Score']
            doors = row['Number of Doors']
            
            # Rule-based labeling logic
            if perf > 0.65 and doors <= 2:
                labels.append('Sports')
            elif efficiency > 0.6 and row['MSRP'] < 30000:
                labels.append('City')
            elif comfort > 0.6 and doors >= 4:
                labels.append('Family')
            else:
                labels.append('Mixed')
        
        return labels
    
    def predict_usage_type(self, car_features):
        """Predict usage type for a single car"""
        prediction = self.dt_classifier.predict([car_features])
        return prediction[0]
    
    def get_cluster_info(self):
        """Return cluster statistics for API"""
        cluster_stats = []
        for cluster_id, name in self.cluster_labels.items():
            cluster_data = self.df[self.df['Cluster'] == cluster_id]
            cluster_stats.append({
                'cluster_id': int(cluster_id),
                'name': name,
                'count': len(cluster_data),
                'avg_performance': float(cluster_data['Performance_Score'].mean()),
                'avg_comfort': float(cluster_data['Comfort_Score'].mean()),
                'avg_efficiency': float(cluster_data['Efficiency_Score'].mean()),
                'avg_price': float(cluster_data['MSRP'].mean())
            })
        return cluster_stats
    
    def get_lr_metrics(self):
        """Return Linear Regression metrics"""
        return self.lr_metrics if self.lr_metrics else None
    
    def save_models(self):
        """Save all trained models to disk"""
        joblib.dump(self.kmeans_model, 'kmeans_model.pkl')
        joblib.dump(self.dt_classifier, 'dt_classifier.pkl')
        joblib.dump(self.lr_model, 'lr_model.pkl')
        joblib.dump(self.lr_scaler, 'lr_scaler.pkl')
        print("✓ All models saved successfully (KMeans, Decision Tree, Linear Regression)")
    
    def load_models(self):
        """Load all trained models from disk"""
        self.kmeans_model = joblib.load('kmeans_model.pkl')
        self.dt_classifier = joblib.load('dt_classifier.pkl')
        self.lr_model = joblib.load('lr_model.pkl')
        self.lr_scaler = joblib.load('lr_scaler.pkl')
        print("✓ All models loaded successfully")