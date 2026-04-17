"""
SHAP (SHapley Additive exPlanations) for Model Interpretability - FIXED VERSION
Explains why model makes specific predictions
"""

import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

class SHAPExplainer:
    def __init__(self, model, X_train, X_test, feature_names=None):
        self.model = model
        self.X_train = X_train
        self.X_test = X_test
        self.feature_names = feature_names if feature_names else X_train.columns.tolist()
        self.explainer = None
        self.shap_values = None
        self.expected_value = None
        
    def create_explainer(self):
        """Create SHAP explainer based on model type"""
        print("🔧 Creating SHAP explainer...")
        
        # For tree-based models
        model_type = str(type(self.model)).lower()
        if 'randomforest' in model_type or 'xgb' in model_type or 'gradientboosting' in model_type:
            self.explainer = shap.TreeExplainer(self.model)
            print("✅ Using TreeExplainer")
        else:
            # For other models, use KernelExplainer (slower but general)
            # Use a smaller sample for kernel explainer
            sample_size = min(100, len(self.X_train))
            X_sample = self.X_train.iloc[:sample_size] if hasattr(self.X_train, 'iloc') else self.X_train[:sample_size]
            self.explainer = shap.KernelExplainer(self.model.predict_proba, X_sample)
            print("✅ Using KernelExplainer")
            
        return self
    
    def calculate_shap_values(self):
        """Calculate SHAP values for test set"""
        print("📊 Calculating SHAP values (this may take a moment)...")
        
        # Use a smaller sample for faster computation
        sample_size = min(100, len(self.X_test))
        if hasattr(self.X_test, 'iloc'):
            X_sample = self.X_test.iloc[:sample_size]
        else:
            X_sample = self.X_test[:sample_size]
        
        # For tree models, we can calculate directly
        if isinstance(self.explainer, shap.TreeExplainer):
            self.shap_values = self.explainer.shap_values(X_sample)
            self.expected_value = self.explainer.expected_value
        else:
            # For kernel explainer
            self.shap_values = self.explainer.shap_values(X_sample)
            self.expected_value = self.explainer.expected_value
        
        # Store the sample for later use
        self.X_sample = X_sample
        
        print("✅ SHAP values calculated")
        return self.shap_values
    
    def plot_summary(self, save_path='outputs/figures/shap_summary.png'):
        """Plot SHAP summary plot"""
        plt.figure(figsize=(12, 8))
        
        try:
            if isinstance(self.shap_values, list):
                # For multi-class, plot for the first class or combine
                # Use the class with highest prediction for each sample
                shap.summary_plot(self.shap_values, self.X_sample, 
                                feature_names=self.feature_names, show=False)
            else:
                shap.summary_plot(self.shap_values, self.X_sample, 
                                feature_names=self.feature_names, show=False)
            
            plt.tight_layout()
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()  # Close to avoid display issues
            print(f"✅ SHAP summary plot saved to {save_path}")
        except Exception as e:
            print(f"⚠️ Could not create summary plot: {e}")
            # Fallback: create a simple bar plot
            self._create_fallback_importance_plot(save_path.replace('summary', 'importance_fallback'))
        
    def plot_importance(self, save_path='outputs/figures/shap_importance.png'):
        """Plot SHAP feature importance"""
        plt.figure(figsize=(10, 8))
        
        try:
            if isinstance(self.shap_values, list):
                shap.summary_plot(self.shap_values, self.X_sample, 
                                feature_names=self.feature_names, 
                                plot_type="bar", show=False)
            else:
                shap.summary_plot(self.shap_values, self.X_sample, 
                                feature_names=self.feature_names, 
                                plot_type="bar", show=False)
            
            plt.tight_layout()
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"✅ SHAP importance plot saved to {save_path}")
        except Exception as e:
            print(f"⚠️ Could not create importance plot: {e}")
            self._create_fallback_importance_plot(save_path)
    
    def _create_fallback_importance_plot(self, save_path):
        """Create a fallback importance plot using absolute SHAP values"""
        print("   Creating fallback importance plot...")
        
        if isinstance(self.shap_values, list):
            # For multi-class, take mean across classes
            shap_abs = np.abs(np.array(self.shap_values)).mean(axis=0).mean(axis=0)
        else:
            shap_abs = np.abs(self.shap_values).mean(axis=0)
        
        # Create DataFrame for plotting
        importance_df = pd.DataFrame({
            'feature': self.feature_names[:len(shap_abs)],
            'importance': shap_abs
        }).sort_values('importance', ascending=True).tail(20)  # Top 20
        
        plt.figure(figsize=(10, 8))
        plt.barh(importance_df['feature'], importance_df['importance'], color='steelblue')
        plt.xlabel('Mean |SHAP Value|')
        plt.title('Feature Importance (SHAP) - Fallback')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"   ✅ Fallback importance plot saved to {save_path}")
    
    def explain_prediction(self, sample_idx=0, save_path='outputs/figures/shap_waterfall.png'):
        """Explain a single prediction with waterfall plot"""
        plt.figure(figsize=(12, 6))
        
        try:
            # Get the sample
            if hasattr(self.X_sample, 'iloc'):
                sample = self.X_sample.iloc[sample_idx:sample_idx+1]
            else:
                sample = self.X_sample[sample_idx:sample_idx+1]
            
            # Get prediction for this sample
            pred = self.model.predict(sample)[0]
            
            # Get SHAP values for this sample
            if isinstance(self.shap_values, list):
                # For multi-class, find which class was predicted
                # Convert prediction to index if needed
                if hasattr(pred, '__iter__'):
                    pred_class = pred[0] if len(pred) > 0 else pred
                else:
                    pred_class = pred
                
                # Try to map prediction to index
                try:
                    if hasattr(self.model, 'classes_'):
                        class_list = list(self.model.classes_)
                        if pred_class in class_list:
                            class_idx = class_list.index(pred_class)
                        else:
                            class_idx = 0
                    else:
                        class_idx = 0
                except:
                    class_idx = 0
                
                # Ensure class_idx is within bounds
                if class_idx >= len(self.shap_values):
                    class_idx = 0
                
                shap_values_sample = self.shap_values[class_idx][sample_idx]
                expected_value = self.expected_value[class_idx] if isinstance(self.expected_value, list) else self.expected_value
            else:
                shap_values_sample = self.shap_values[sample_idx]
                expected_value = self.expected_value
            
            # Create waterfall plot using the correct method for newer SHAP versions
            # Try different approaches based on SHAP version
            try:
                # Method 1: Using waterfall_plot (older versions)
                shap.waterfall_plot(
                    expected_value,
                    shap_values_sample,
                    sample.iloc[0] if hasattr(sample, 'iloc') else sample[0],
                    max_display=15,
                    show=False
                )
            except TypeError:
                try:
                    # Method 2: Using waterfall_plot with different signature
                    shap.plots._waterfall.waterfall_plot(
                        expected_value,
                        shap_values_sample,
                        features=sample.iloc[0] if hasattr(sample, 'iloc') else sample[0],
                        max_display=15,
                        show=False
                    )
                except:
                    # Method 3: Create a simple bar chart instead
                    self._create_fallback_waterfall(shap_values_sample, sample, save_path)
                    return
                    
            except Exception as e:
                print(f"   ⚠️ Waterfall plot failed: {e}")
                self._create_fallback_waterfall(shap_values_sample, sample, save_path)
                return
            
            plt.tight_layout()
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"✅ Waterfall plot for sample {sample_idx} saved to {save_path}")
            
        except Exception as e:
            print(f"⚠️ Could not create waterfall plot: {e}")
            self._create_fallback_waterfall(None, None, save_path)
    
    def _create_fallback_waterfall(self, shap_values_sample=None, sample=None, save_path='outputs/figures/shap_waterfall.png'):
        """Create a fallback bar chart when waterfall plot fails"""
        print("   Creating fallback explanation plot...")
        
        if shap_values_sample is not None and sample is not None:
            # Create a DataFrame of feature contributions
            if hasattr(sample, 'iloc'):
                sample_values = sample.iloc[0]
            else:
                sample_values = sample
            
            # Get top positive and negative contributors
            contributions = pd.DataFrame({
                'feature': self.feature_names[:len(shap_values_sample)],
                'shap_value': shap_values_sample,
                'feature_value': sample_values[:len(shap_values_sample)]
            })
            
            contributions = contributions.sort_values('shap_value', ascending=False)
            
            # Plot
            fig, axes = plt.subplots(1, 2, figsize=(14, 6))
            
            # Positive contributors
            pos = contributions.head(10)
            axes[0].barh(pos['feature'], pos['shap_value'], color='green')
            axes[0].set_title('Top Positive Contributors (Push to HIGHER performance)', fontsize=12)
            axes[0].set_xlabel('SHAP Value')
            
            # Negative contributors
            neg = contributions.tail(10)
            axes[1].barh(neg['feature'], neg['shap_value'], color='red')
            axes[1].set_title('Top Negative Contributors (Push to LOWER performance)', fontsize=12)
            axes[1].set_xlabel('SHAP Value')
            
            plt.tight_layout()
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"   ✅ Fallback explanation plot saved to {save_path}")
        else:
            # Create a simple text report
            with open(save_path.replace('.png', '.txt'), 'w') as f:
                f.write("SHAP Explanation (Text Fallback)\n")
                f.write("="*50 + "\n")
                f.write("Waterfall plot could not be generated.\n")
                f.write("Please ensure SHAP is properly installed.\n")
                f.write("\nRun: pip install shap --upgrade\n")
            print(f"   ⚠️ Created text fallback at {save_path.replace('.png', '.txt')}")
    
    def get_top_features(self, n=10):
        """Get top features by SHAP importance"""
        try:
            if isinstance(self.shap_values, list):
                # Average absolute SHAP values across all classes
                shap_abs = np.abs(np.array(self.shap_values)).mean(axis=0).mean(axis=0)
            else:
                shap_abs = np.abs(self.shap_values).mean(axis=0)
            
            importance_df = pd.DataFrame({
                'feature': self.feature_names[:len(shap_abs)],
                'importance': shap_abs
            }).sort_values('importance', ascending=False)
            
            print(f"\n📊 Top {n} Features by SHAP Importance:")
            print(importance_df.head(n).to_string(index=False))
            
            return importance_df
        except Exception as e:
            print(f"⚠️ Could not get top features: {e}")
            return pd.DataFrame()
    
    def create_report(self, save_path='outputs/reports/shap_analysis.txt'):
        """Generate SHAP analysis report"""
        import os
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        try:
            importance_df = self.get_top_features(15)
            
            with open(save_path, 'w') as f:
                f.write("=" * 60 + "\n")
                f.write("SHAP ANALYSIS REPORT\n")
                f.write("=" * 60 + "\n\n")
                
                # Top features
                f.write("TOP 15 MOST IMPORTANT FEATURES:\n")
                f.write("-" * 40 + "\n")
                if not importance_df.empty:
                    for idx, row in importance_df.head(15).iterrows():
                        f.write(f"{row['feature']}: {row['importance']:.4f}\n")
                else:
                    f.write("Could not calculate feature importance.\n")
                
                f.write("\n\n" + "=" * 60 + "\n")
                f.write("INTERPRETATION GUIDE\n")
                f.write("=" * 60 + "\n")
                f.write("• Positive SHAP values → Push prediction toward HIGHER performance\n")
                f.write("• Negative SHAP values → Push prediction toward LOWER performance\n")
                f.write("• Larger absolute values → More important for the prediction\n")
            
            print(f"✅ SHAP report saved to {save_path}")
        except Exception as e:
            print(f"⚠️ Could not create report: {e}")

# Standalone execution
if __name__ == "__main__":
    import joblib
    import sys
    sys.path.append('.')
    
    # Load model and data
    try:
        model = joblib.load('models/best_model.pkl')
        print("✅ Model loaded")
    except:
        print("⚠️ No model found, loading Random Forest...")
        try:
            model = joblib.load('models/random_forest.pkl')
        except:
            print("❌ No models found. Please train models first.")
            sys.exit(1)
    
    df = pd.read_csv('data/processed/employee_data_processed.csv')
    print(f"✅ Data loaded: {df.shape}")
    
    # Prepare data
    X = df.drop(columns=['performance_rating', 'employee_id', 'performance_score'], errors='ignore')
    y = df['performance_rating']
    
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print(f"✅ Train shape: {X_train.shape}, Test shape: {X_test.shape}")
    
    # Create SHAP explainer
    explainer = SHAPExplainer(model, X_train, X_test)
    explainer.create_explainer()
    explainer.calculate_shap_values()
    
    # Generate outputs
    explainer.plot_summary()
    explainer.plot_importance()
    explainer.explain_prediction(sample_idx=0)
    explainer.create_report()
    
    print("\n✅ SHAP analysis complete!")