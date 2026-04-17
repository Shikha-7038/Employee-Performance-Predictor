"""
Data Preprocessing Pipeline - FIXED VERSION
Handles missing values, outliers, and prepares data for modeling
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, RobustScaler
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

class DataPreprocessor:
    def __init__(self, df):
        self.df = df.copy()
        self.numerical_cols = []
        self.categorical_cols = []
        self.scaler = RobustScaler()
        self.label_encoders = {}
        
    def identify_column_types(self):
        """Identify numerical and categorical columns"""
        # Exclude target and ID columns
        exclude_cols = ['employee_id', 'performance_score', 'performance_rating']
        
        self.numerical_cols = self.df.select_dtypes(include=['int64', 'float64']).columns.tolist()
        self.categorical_cols = self.df.select_dtypes(include=['object']).columns.tolist()
        
        # Remove excluded columns
        self.numerical_cols = [col for col in self.numerical_cols if col not in exclude_cols]
        self.categorical_cols = [col for col in self.categorical_cols if col not in exclude_cols]
        
        print(f"📊 Identified {len(self.numerical_cols)} numerical columns")
        print(f"📊 Identified {len(self.categorical_cols)} categorical columns")
        
        return self
    
    def handle_missing_values(self):
        """Handle missing values in the dataset"""
        missing_before = self.df.isnull().sum().sum()
        
        # Numerical: fill with median
        for col in self.numerical_cols:
            if self.df[col].isnull().any():
                self.df[col].fillna(self.df[col].median(), inplace=True)
        
        # Categorical: fill with mode
        for col in self.categorical_cols:
            if self.df[col].isnull().any():
                mode_val = self.df[col].mode()[0] if len(self.df[col].mode()) > 0 else 'Unknown'
                self.df[col].fillna(mode_val, inplace=True)
        
        missing_after = self.df.isnull().sum().sum()
        print(f"✅ Missing values handled: {missing_before} → {missing_after}")
        
        return self
    
    def handle_outliers(self):
        """Handle outliers using IQR method (less aggressive)"""
        outliers_removed = 0
        
        for col in self.numerical_cols:
            Q1 = self.df[col].quantile(0.25)
            Q3 = self.df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 3 * IQR  # Less aggressive (3 instead of 1.5)
            upper_bound = Q3 + 3 * IQR
            
            # Count outliers
            outliers = self.df[(self.df[col] < lower_bound) | (self.df[col] > upper_bound)].shape[0]
            outliers_removed += outliers
            
            # Cap outliers
            self.df[col] = self.df[col].clip(lower_bound, upper_bound)
        
        print(f"✅ Outliers handled: {outliers_removed} values capped")
        return self
    
    def encode_categorical(self):
        """Encode categorical variables"""
        for col in self.categorical_cols:
            le = LabelEncoder()
            self.df[col] = le.fit_transform(self.df[col].astype(str))
            self.label_encoders[col] = le
        
        print(f"✅ Encoded {len(self.categorical_cols)} categorical columns")
        return self
    
    def scale_features(self):
        """Scale numerical features"""
        if len(self.numerical_cols) > 0:
            self.df[self.numerical_cols] = self.scaler.fit_transform(self.df[self.numerical_cols])
            print(f"✅ Scaled {len(self.numerical_cols)} numerical columns")
        return self
    
    def create_features(self):
        """Create additional features safely (avoiding division by zero)"""
        # Interaction features with safety checks
        self.df['experience_per_age'] = self.df['experience_years'] / (self.df['age'] + 1)
        self.df['efficiency_score'] = self.df['story_points_completed'] / (self.df['avg_task_delay_days'] + 1)
        self.df['engagement_score'] = (self.df['training_hours'] + self.df['certifications_count'] * 10) / 100
        
        # Replace infinite values with NaN, then fill with 0
        self.df = self.df.replace([np.inf, -np.inf], np.nan)
        self.df.fillna(0, inplace=True)
        
        # Add to numerical columns
        self.numerical_cols.extend(['experience_per_age', 'efficiency_score', 'engagement_score'])
        
        print(f"✅ Created 3 new features")
        return self
    
    def prepare_for_modeling(self, target_col='performance_rating', test_size=0.2):
        """Prepare data for model training"""
        # Make sure no NaN values exist
        assert not self.df.isnull().any().any(), "Data still contains NaN values!"
        
        X = self.df.drop(columns=[target_col, 'employee_id', 'performance_score'], errors='ignore')
        y = self.df[target_col]
        
        # Final check for NaN in features
        if X.isnull().any().any():
            print("⚠️ Found NaN in features, filling with 0...")
            X = X.fillna(0)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        print(f"\n📊 Data split complete:")
        print(f"   Training: {X_train.shape}")
        print(f"   Testing: {X_test.shape}")
        print(f"   Target distribution:\n{y_train.value_counts(normalize=True)}")
        
        return X_train, X_test, y_train, y_test
    
    def run_full_pipeline(self):
        """Run complete preprocessing pipeline"""
        print("=" * 50)
        print("🔄 Starting Data Preprocessing Pipeline")
        print("=" * 50)
        
        self.identify_column_types()
        self.handle_missing_values()
        self.handle_outliers()
        self.encode_categorical()
        self.scale_features()
        self.create_features()
        
        # Final sanity check
        print("\n🔍 Running final sanity checks...")
        assert not self.df.isnull().any().any(), "Pipeline produced NaN values!"
        print("✅ No NaN values in processed data!")
        
        print("=" * 50)
        print("✅ Preprocessing Complete!")
        print("=" * 50)
        
        return self