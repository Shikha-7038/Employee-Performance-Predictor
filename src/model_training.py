"""
Model Training Pipeline - FIXED VERSION
Trains multiple models and selects the best one
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import cross_val_score, GridSearchCV, StratifiedKFold
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                           classification_report, confusion_matrix, roc_auc_score)
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
import warnings
warnings.filterwarnings('ignore')

class ModelTrainer:
    def __init__(self, X_train, X_test, y_train, y_test):
        self.X_train = X_train.copy()
        self.X_test = X_test.copy()
        self.y_train = y_train.copy()
        self.y_test = y_test.copy()
        self.models = {}
        self.results = {}
        self.best_model = None
        
        # Handle missing values immediately
        self._handle_missing_values()
        
    def _handle_missing_values(self):
        """Handle any missing values in the data"""
        print("\n🔧 Checking for missing values...")
        
        # Check for NaN in training data
        train_nan_count = self.X_train.isnull().sum().sum()
        test_nan_count = self.X_test.isnull().sum().sum()
        
        print(f"   Training data NaNs: {train_nan_count}")
        print(f"   Test data NaNs: {test_nan_count}")
        
        if train_nan_count > 0 or test_nan_count > 0:
            print("   ⚠️ Found missing values! Imputing with median...")
            
            # For numerical columns, fill with median
            numeric_cols = self.X_train.select_dtypes(include=[np.number]).columns
            for col in numeric_cols:
                median_val = self.X_train[col].median()
                self.X_train[col].fillna(median_val, inplace=True)
                self.X_test[col].fillna(median_val, inplace=True)
            
            # For categorical columns, fill with mode
            categorical_cols = self.X_train.select_dtypes(include=['object']).columns
            for col in categorical_cols:
                mode_val = self.X_train[col].mode()[0] if len(self.X_train[col].mode()) > 0 else 'Unknown'
                self.X_train[col].fillna(mode_val, inplace=True)
                self.X_test[col].fillna(mode_val, inplace=True)
            
            print("   ✅ Missing values handled")
        else:
            print("   ✅ No missing values found")
    
    def define_models(self):
        """Define models to train"""
        self.models = {
            'Logistic Regression': LogisticRegression(
                max_iter=1000, 
                random_state=42,
                class_weight='balanced'
            ),
            'Decision Tree': DecisionTreeClassifier(
                random_state=42,
                class_weight='balanced'
            ),
            'Random Forest': RandomForestClassifier(
                n_estimators=100,
                random_state=42,
                class_weight='balanced',
                n_jobs=-1
            ),
            'Gradient Boosting': GradientBoostingClassifier(
                n_estimators=100,
                random_state=42
            ),
            'XGBoost': XGBClassifier(
                n_estimators=100,
                random_state=42,
                use_label_encoder=False,
                eval_metric='mlogloss',
                verbosity=0
            )
        }
        print(f"✅ Defined {len(self.models)} models for training")
        
    def train_and_evaluate(self):
        """Train all models and evaluate performance"""
        print("\n" + "=" * 60)
        print("🚀 TRAINING MODELS")
        print("=" * 60)
        
        # Encode target labels if they are strings
        if self.y_train.dtype == 'object':
            print("\n📝 Encoding target labels...")
            self.label_encoder = LabelEncoder()
            self.y_train_encoded = self.label_encoder.fit_transform(self.y_train)
            self.y_test_encoded = self.label_encoder.transform(self.y_test)
            self.class_names = self.label_encoder.classes_
            print(f"   Classes: {list(self.class_names)}")
        else:
            self.y_train_encoded = self.y_train
            self.y_test_encoded = self.y_test
            self.class_names = sorted(set(self.y_train_encoded))
        
        for name, model in self.models.items():
            print(f"\n📊 Training {name}...")
            
            try:
                # Train model
                model.fit(self.X_train, self.y_train_encoded)
                
                # Predictions
                y_pred = model.predict(self.X_test)
                
                # Calculate metrics
                metrics = {
                    'Accuracy': accuracy_score(self.y_test_encoded, y_pred),
                    'Precision (macro)': precision_score(self.y_test_encoded, y_pred, average='macro', zero_division=0),
                    'Recall (macro)': recall_score(self.y_test_encoded, y_pred, average='macro', zero_division=0),
                    'F1 Score (macro)': f1_score(self.y_test_encoded, y_pred, average='macro', zero_division=0),
                }
                
                # Cross-validation (only if enough samples)
                if len(self.X_train) > 50:
                    try:
                        cv_scores = cross_val_score(model, self.X_train, self.y_train_encoded, 
                                                   cv=min(5, len(self.X_train)//10), scoring='f1_macro')
                        metrics['CV F1 (mean)'] = cv_scores.mean()
                        metrics['CV F1 (std)'] = cv_scores.std()
                    except:
                        metrics['CV F1 (mean)'] = 0
                        metrics['CV F1 (std)'] = 0
                else:
                    metrics['CV F1 (mean)'] = 0
                    metrics['CV F1 (std)'] = 0
                
                # Store results
                self.results[name] = {
                    'model': model,
                    'metrics': metrics,
                    'predictions': y_pred,
                }
                
                # Print results
                print(f"   ✅ Accuracy: {metrics['Accuracy']:.4f}")
                print(f"   ✅ F1 Score: {metrics['F1 Score (macro)']:.4f}")
                if metrics['CV F1 (mean)'] > 0:
                    print(f"   ✅ CV F1: {metrics['CV F1 (mean)']:.4f} (±{metrics['CV F1 (std)']:.4f})")
                    
            except Exception as e:
                print(f"   ❌ Error training {name}: {str(e)[:100]}")
                continue
        
        # Find best model
        if self.results:
            best_name = max(self.results, key=lambda x: self.results[x]['metrics']['F1 Score (macro)'])
            self.best_model = self.results[best_name]['model']
            print("\n" + "=" * 60)
            print(f"🏆 BEST MODEL: {best_name}")
            print(f"   F1 Score: {self.results[best_name]['metrics']['F1 Score (macro)']:.4f}")
            print("=" * 60)
        else:
            print("\n❌ No models trained successfully!")
        
        return self.results
    
    def hyperparameter_tuning(self, model_name='Random Forest'):
        """Perform hyperparameter tuning for the best model"""
        print(f"\n🔧 Hyperparameter Tuning for {model_name}...")
        
        if model_name == 'Random Forest':
            param_grid = {
                'n_estimators': [100, 200],
                'max_depth': [10, 20, None],
                'min_samples_split': [2, 5],
                'min_samples_leaf': [1, 2]
            }
            model = RandomForestClassifier(random_state=42, class_weight='balanced', n_jobs=-1)
            
        elif model_name == 'XGBoost':
            param_grid = {
                'n_estimators': [100, 200],
                'max_depth': [3, 5, 7],
                'learning_rate': [0.01, 0.1],
                'subsample': [0.8, 1.0]
            }
            model = XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='mlogloss', verbosity=0)
            
        else:
            print(f"⚠️ Tuning not implemented for {model_name}")
            return None
        
        # Grid search with smaller CV for speed
        try:
            cv = StratifiedKFold(n_splits=min(3, len(self.X_train)//20), shuffle=True, random_state=42)
            grid_search = GridSearchCV(
                model, param_grid, cv=cv, 
                scoring='f1_macro', n_jobs=-1, verbose=0
            )
            grid_search.fit(self.X_train, self.y_train_encoded)
            
            print(f"\n✅ Best parameters: {grid_search.best_params_}")
            print(f"✅ Best CV F1 Score: {grid_search.best_score_:.4f}")
            
            # Evaluate on test set
            tuned_model = grid_search.best_estimator_
            y_pred = tuned_model.predict(self.X_test)
            test_f1 = f1_score(self.y_test_encoded, y_pred, average='macro')
            print(f"✅ Test F1 Score: {test_f1:.4f}")
            
            return tuned_model
            
        except Exception as e:
            print(f"❌ Tuning failed: {e}")
            return None
    
    def detailed_report(self):
        """Generate detailed classification report"""
        print("\n" + "=" * 60)
        print("📋 DETAILED CLASSIFICATION REPORTS")
        print("=" * 60)
        
        for name, result in self.results.items():
            print(f"\n🔹 {name}")
            print("-" * 40)
            print(classification_report(self.y_test_encoded, result['predictions'], 
                                        target_names=self.class_names, zero_division=0))
            print(f"\nConfusion Matrix:")
            print(confusion_matrix(self.y_test_encoded, result['predictions']))
    
    def save_models(self, path='models/'):
        """Save all trained models"""
        import os
        os.makedirs(path, exist_ok=True)
        
        for name, result in self.results.items():
            model_path = f"{path}/{name.lower().replace(' ', '_')}.pkl"
            joblib.dump(result['model'], model_path)
            print(f"✅ Saved {name} to {model_path}")
        
        # Save best model separately
        if self.best_model:
            joblib.dump(self.best_model, f"{path}/best_model.pkl")
            print(f"✅ Saved best model to {path}/best_model.pkl")
        
        # Save label encoder
        if hasattr(self, 'label_encoder'):
            joblib.dump(self.label_encoder, f"{path}/label_encoder.pkl")
            print(f"✅ Saved label encoder to {path}/label_encoder.pkl")

# Standalone execution
if __name__ == "__main__":
    # Load preprocessed data
    df = pd.read_csv('data/processed/employee_data_processed.csv')
    
    # Prepare data
    X = df.drop(columns=['performance_rating', 'employee_id', 'performance_score'])
    y = df['performance_rating']
    
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Train models
    trainer = ModelTrainer(X_train, X_test, y_train, y_test)
    trainer.define_models()
    results = trainer.train_and_evaluate()
    trainer.detailed_report()
    trainer.save_models()
    
    # Hyperparameter tuning (optional)
    tuned_rf = trainer.hyperparameter_tuning('Random Forest')