import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import warnings
warnings.filterwarnings('ignore')

class CarDataPreprocessor:
    """
    Handles data loading, cleaning, and feature engineering
    Creates normalized scores for Performance, Comfort, and Efficiency
    """
    
    def __init__(self, csv_path='cars_dataset.csv'):
        self.csv_path = csv_path
        self.scaler = MinMaxScaler()
        self.df = None
        
    def load_data(self):
        """Load and perform initial cleaning"""
        self.df = pd.read_csv(self.csv_path)
        
        # Handle missing values
        self.df['Engine HP'].fillna(self.df['Engine HP'].median(), inplace=True)
        self.df['Engine Cylinders'].fillna(self.df['Engine Cylinders'].median(), inplace=True)
        self.df['Number of Doors'].fillna(4, inplace=True)
        
        # Remove rows with critical missing data
        self.df.dropna(subset=['Make', 'Model', 'MSRP'], inplace=True)
        
        # Remove duplicates
        self.df.drop_duplicates(subset=['Make', 'Model', 'Year'], inplace=True)
        
        return self.df
    
    def create_performance_score(self):
        """
        Performance Score = Normalized(Engine HP + Engine Cylinders + Popularity)
        Higher HP, more cylinders, and popularity indicate better performance
        """
        perf_features = self.df[['Engine HP', 'Engine Cylinders', 'Popularity']].copy()
        
        # Normalize each component
        perf_normalized = self.scaler.fit_transform(perf_features)
        
        # Weighted average: HP (50%), Cylinders (30%), Popularity (20%)
        self.df['Performance_Score'] = (
            perf_normalized[:, 0] * 0.5 + 
            perf_normalized[:, 1] * 0.3 + 
            perf_normalized[:, 2] * 0.2
        )
        
    def create_comfort_score(self):
        """
        Comfort Score = Normalized(Vehicle Size encoding + Number of Doors)
        Larger vehicles and more doors typically mean more comfort
        """
        # Encode Vehicle Size: Compact=1, Midsize=2, Large=3
        size_mapping = {'Compact': 1, 'Midsize': 2, 'Large': 3}
        self.df['Size_Encoded'] = self.df['Vehicle Size'].map(size_mapping).fillna(2)
        
        comfort_features = self.df[['Size_Encoded', 'Number of Doors']].copy()
        comfort_normalized = self.scaler.fit_transform(comfort_features)
        
        # Equal weighting
        self.df['Comfort_Score'] = (
            comfort_normalized[:, 0] * 0.5 + 
            comfort_normalized[:, 1] * 0.5
        )
        
    def create_efficiency_score(self):
        """
        Efficiency Score = Normalized(highway MPG + city MPG)
        Higher MPG = better fuel efficiency
        """
        efficiency_features = self.df[['highway MPG', 'city mpg']].copy()
        efficiency_normalized = self.scaler.fit_transform(efficiency_features)
        
        # Highway (60%), City (40%) - highway is more representative
        self.df['Efficiency_Score'] = (
            efficiency_normalized[:, 0] * 0.6 + 
            efficiency_normalized[:, 1] * 0.4
        )
    
    def encode_categorical_features(self):
        """Create binary encodings for filtering"""
        # Fuel Type
        self.df['Is_Premium'] = self.df['Engine Fuel Type'].str.contains('premium', case=False, na=False).astype(int)
        
        # Transmission
        self.df['Is_Automatic'] = self.df['Transmission Type'].str.contains('AUTOMATIC', case=False, na=False).astype(int)
        
        return self.df
    
    def preprocess(self):
        """Main preprocessing pipeline"""
        print("Loading data...")
        self.load_data()
        
        print("Creating Performance Score...")
        self.create_performance_score()
        
        print("Creating Comfort Score...")
        self.create_comfort_score()
        
        print("Creating Efficiency Score...")
        self.create_efficiency_score()
        
        print("Encoding categorical features...")
        self.encode_categorical_features()
        
        print(f"✓ Preprocessing complete! Total cars: {len(self.df)}")
        return self.df
    
    def get_features_for_ml(self):
        """Return features needed for ML models"""
        return self.df[['Performance_Score', 'Comfort_Score', 'Efficiency_Score', 'MSRP']]