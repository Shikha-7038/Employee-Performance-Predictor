"""
Model Evaluation Module
Comprehensive evaluation of trained models
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc,
    precision_recall_curve, average_precision_score,
    cohen_kappa_score, matthews_corrcoef, log_loss,
    roc_auc_score
)
from sklearn.calibration import calibration_curve
import warnings
warnings.filterwarnings('ignore')

class ModelEvaluator:
    """
    Comprehensive model evaluation class
    """
    
    def __init__(self, model, X_test, y_test, class_names=None):
        """
        Initialize evaluator
        
        Parameters:
        -----------
        model : trained model
            The model to evaluate
        X_test : pd.DataFrame or np.array
            Test features
        y_test : pd.Series or np.array
            Test labels
        class_names : list
            Names of classes
        """
        self.model = model
        self.X_test = X_test
        self.y_test = y_test
        self.class_names = class_names if class_names else ['Low', 'Medium', 'High']
        
        # Make predictions
        self.y_pred = model.predict(X_test)
        
        # Get probabilities if available
        if hasattr(model, 'predict_proba'):
            self.y_pred_proba = model.predict_proba(X_test)
        else:
            self.y_pred_proba = None
    
    def calculate_basic_metrics(self):
        """
        Calculate basic classification metrics
        
        Returns:
        --------
        dict : Dictionary of metrics
        """
        metrics = {
            'accuracy': accuracy_score(self.y_test, self.y_pred),
            'precision_macro': precision_score(self.y_test, self.y_pred, average='macro'),
            'recall_macro': recall_score(self.y_test, self.y_pred, average='macro'),
            'f1_macro': f1_score(self.y_test, self.y_pred, average='macro'),
            'precision_weighted': precision_score(self.y_test, self.y_pred, average='weighted'),
            'recall_weighted': recall_score(self.y_test, self.y_pred, average='weighted'),
            'f1_weighted': f1_score(self.y_test, self.y_pred, average='weighted'),
            'kappa_score': cohen_kappa_score(self.y_test, self.y_pred),
            'matthews_corrcoef': matthews_corrcoef(self.y_test, self.y_pred)
        }
        
        # Add per-class metrics
        for i, class_name in enumerate(self.class_names):
            metrics[f'precision_{class_name}'] = precision_score(
                self.y_test, self.y_pred, labels=[class_name], average='micro', zero_division=0
            )
            metrics[f'recall_{class_name}'] = recall_score(
                self.y_test, self.y_pred, labels=[class_name], average='micro', zero_division=0
            )
            metrics[f'f1_{class_name}'] = f1_score(
                self.y_test, self.y_pred, labels=[class_name], average='micro', zero_division=0
            )
        
        # Add probability metrics if available
        if self.y_pred_proba is not None:
            try:
                metrics['log_loss'] = log_loss(self.y_test, self.y_pred_proba)
            except:
                metrics['log_loss'] = None
        
        return metrics
    
    def plot_confusion_matrix(self, save_path='outputs/figures/confusion_matrix.png'):
        """
        Plot and save confusion matrix
        """
        cm = confusion_matrix(self.y_test, self.y_pred)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=self.class_names, 
                    yticklabels=self.class_names)
        plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
        plt.xlabel('Predicted Label', fontsize=12)
        plt.ylabel('True Label', fontsize=12)
        
        # Add percentages
        cm_percent = cm / cm.sum(axis=1)[:, np.newaxis] * 100
        for i in range(len(self.class_names)):
            for j in range(len(self.class_names)):
                plt.text(j+0.5, i+0.7, f'({cm_percent[i,j]:.1f}%)', 
                        ha='center', va='center', fontsize=10, color='gray')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"✅ Confusion matrix saved to {save_path}")
        
        return cm
    
    def plot_classification_report(self, save_path='outputs/figures/classification_report.png'):
        """
        Plot classification report as heatmap
        """
        report = classification_report(self.y_test, self.y_pred, 
                                       target_names=self.class_names, 
                                       output_dict=True)
        
        # Extract metrics
        metrics_df = pd.DataFrame(report).transpose()
        metrics_df = metrics_df.drop('support', axis=1)
        metrics_df = metrics_df.drop('accuracy', axis=0)
        
        plt.figure(figsize=(10, 6))
        sns.heatmap(metrics_df.iloc[:-1].astype(float), annot=True, fmt='.3f', 
                    cmap='RdYlGn', center=0.5, cbar_kws={'label': 'Score'})
        plt.title('Classification Report', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"✅ Classification report saved to {save_path}")
        
        return report
    
    def plot_roc_curves(self, save_path='outputs/figures/roc_curves.png'):
        """
        Plot ROC curves for multi-class classification (One-vs-Rest)
        """
        if self.y_pred_proba is None:
            print("⚠️ No probability predictions available for ROC curves")
            return None
        
        # Convert labels to numeric
        from sklearn.preprocessing import LabelEncoder
        le = LabelEncoder()
        y_test_encoded = le.fit_transform(self.y_test)
        
        plt.figure(figsize=(10, 8))
        
        for i, class_name in enumerate(self.class_names):
            # Create binary labels for current class
            y_binary = (y_test_encoded == i).astype(int)
            
            # Get probabilities for current class
            class_probs = self.y_pred_proba[:, i]
            
            # Calculate ROC curve
            fpr, tpr, _ = roc_curve(y_binary, class_probs)
            roc_auc = auc(fpr, tpr)
            
            # Plot ROC curve
            plt.plot(fpr, tpr, lw=2, 
                    label=f'{class_name} (AUC = {roc_auc:.3f})')
        
        # Plot diagonal line
        plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Classifier')
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('ROC Curves (One-vs-Rest)', fontsize=16, fontweight='bold')
        plt.legend(loc='lower right')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"✅ ROC curves saved to {save_path}")
        
        return None
    
    def plot_precision_recall_curves(self, save_path='outputs/figures/precision_recall_curves.png'):
        """
        Plot Precision-Recall curves for each class
        """
        if self.y_pred_proba is None:
            print("⚠️ No probability predictions available for Precision-Recall curves")
            return None
        
        from sklearn.preprocessing import LabelEncoder
        le = LabelEncoder()
        y_test_encoded = le.fit_transform(self.y_test)
        
        plt.figure(figsize=(10, 8))
        
        for i, class_name in enumerate(self.class_names):
            # Create binary labels
            y_binary = (y_test_encoded == i).astype(int)
            
            # Get probabilities
            class_probs = self.y_pred_proba[:, i]
            
            # Calculate precision-recall curve
            precision, recall, _ = precision_recall_curve(y_binary, class_probs)
            ap_score = average_precision_score(y_binary, class_probs)
            
            # Plot curve
            plt.plot(recall, precision, lw=2,
                    label=f'{class_name} (AP = {ap_score:.3f})')
        
        plt.xlabel('Recall', fontsize=12)
        plt.ylabel('Precision', fontsize=12)
        plt.title('Precision-Recall Curves', fontsize=16, fontweight='bold')
        plt.legend(loc='lower left')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"✅ Precision-Recall curves saved to {save_path}")
        
        return None
    
    def plot_calibration_curves(self, save_path='outputs/figures/calibration_curves.png'):
        """
        Plot calibration curves for model probability calibration
        """
        if self.y_pred_proba is None:
            print("⚠️ No probability predictions available for calibration curves")
            return None
        
        from sklearn.preprocessing import LabelEncoder
        le = LabelEncoder()
        y_test_encoded = le.fit_transform(self.y_test)
        
        plt.figure(figsize=(10, 8))
        
        for i, class_name in enumerate(self.class_names):
            # Create binary labels
            y_binary = (y_test_encoded == i).astype(int)
            
            # Get probabilities
            class_probs = self.y_pred_proba[:, i]
            
            # Calculate calibration curve
            prob_true, prob_pred = calibration_curve(y_binary, class_probs, n_bins=10)
            
            # Plot
            plt.plot(prob_pred, prob_true, marker='o', lw=2, label=f'{class_name}')
        
        # Perfect calibration line
        plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Perfectly Calibrated')
        
        plt.xlabel('Mean Predicted Probability', fontsize=12)
        plt.ylabel('Fraction of Positives', fontsize=12)
        plt.title('Calibration Curves', fontsize=16, fontweight='bold')
        plt.legend(loc='lower right')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"✅ Calibration curves saved to {save_path}")
        
        return None
    
    def plot_feature_importance(self, feature_names=None, top_n=20, 
                                 save_path='outputs/figures/feature_importance.png'):
        """
        Plot feature importance if model supports it
        """
        # Check if model has feature_importances_ attribute
        if hasattr(self.model, 'feature_importances_'):
            importances = self.model.feature_importances_
        elif hasattr(self.model, 'coef_'):
            # For linear models, use absolute coefficients
            if len(self.model.coef_.shape) > 1:
                importances = np.mean(np.abs(self.model.coef_), axis=0)
            else:
                importances = np.abs(self.model.coef_)
        else:
            print("⚠️ Model doesn't support feature importance")
            return None
        
        # Get feature names
        if feature_names is None:
            if hasattr(self.X_test, 'columns'):
                feature_names = self.X_test.columns
            else:
                feature_names = [f'Feature_{i}' for i in range(len(importances))]
        
        # Create DataFrame
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False).head(top_n)
        
        # Plot
        plt.figure(figsize=(10, 8))
        plt.barh(importance_df['feature'], importance_df['importance'], color='steelblue')
        plt.xlabel('Importance', fontsize=12)
        plt.ylabel('Feature', fontsize=12)
        plt.title(f'Top {top_n} Feature Importance', fontsize=16, fontweight='bold')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"✅ Feature importance plot saved to {save_path}")
        
        return importance_df
    
    def plot_error_analysis(self, save_path='outputs/figures/error_analysis.png'):
        """
        Analyze misclassified samples
        """
        # Find misclassified indices
        misclassified_idx = np.where(self.y_pred != self.y_test)[0]
        
        print(f"\n📊 Error Analysis:")
        print(f"   Total misclassified: {len(misclassified_idx)} / {len(self.y_test)}")
        print(f"   Error rate: {len(misclassified_idx)/len(self.y_test)*100:.2f}%")
        
        # Per-class error analysis
        error_df = pd.DataFrame({
            'True': self.y_test,
            'Predicted': self.y_pred
        })
        error_df['Correct'] = error_df['True'] == error_df['Predicted']
        
        error_by_class = error_df[~error_df['Correct']].groupby('True').size()
        total_by_class = error_df.groupby('True').size()
        
        error_rates = (error_by_class / total_by_class * 100).fillna(0)
        
        print(f"\n   Error rates by class:")
        for class_name in self.class_names:
            rate = error_rates.get(class_name, 0)
            print(f"      {class_name}: {rate:.1f}%")
        
        # Plot error analysis
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Error counts by class
        error_by_class.plot(kind='bar', ax=axes[0], color='coral')
        axes[0].set_title('Misclassifications by True Class', fontsize=12, fontweight='bold')
        axes[0].set_xlabel('True Class')
        axes[0].set_ylabel('Number of Misclassifications')
        
        # Error rates by class
        error_rates.plot(kind='bar', ax=axes[1], color='skyblue')
        axes[1].set_title('Error Rate by Class', fontsize=12, fontweight='bold')
        axes[1].set_xlabel('True Class')
        axes[1].set_ylabel('Error Rate (%)')
        axes[1].axhline(y=error_rates.mean(), color='red', linestyle='--', label=f"Avg: {error_rates.mean():.1f}%")
        axes[1].legend()
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"✅ Error analysis plot saved to {save_path}")
        
        return error_rates
    
    def generate_evaluation_report(self, save_path='outputs/reports/model_evaluation.txt'):
        """
        Generate comprehensive evaluation report
        """
        import os
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        metrics = self.calculate_basic_metrics()
        
        with open(save_path, 'w') as f:
            f.write("="*70 + "\n")
            f.write("MODEL EVALUATION REPORT\n")
            f.write("="*70 + "\n\n")
            
            f.write("📊 BASIC METRICS\n")
            f.write("-"*40 + "\n")
            f.write(f"Accuracy:              {metrics['accuracy']:.4f}\n")
            f.write(f"Macro F1 Score:        {metrics['f1_macro']:.4f}\n")
            f.write(f"Macro Precision:       {metrics['precision_macro']:.4f}\n")
            f.write(f"Macro Recall:          {metrics['recall_macro']:.4f}\n")
            f.write(f"Weighted F1 Score:     {metrics['f1_weighted']:.4f}\n")
            f.write(f"Cohen's Kappa:         {metrics['kappa_score']:.4f}\n")
            f.write(f"Matthews Corr Coef:    {metrics['matthews_corrcoef']:.4f}\n")
            
            if metrics.get('log_loss'):
                f.write(f"Log Loss:              {metrics['log_loss']:.4f}\n")
            
            f.write("\n\n📈 PER-CLASS METRICS\n")
            f.write("-"*40 + "\n")
            for class_name in self.class_names:
                f.write(f"\n{class_name}:\n")
                f.write(f"   Precision: {metrics[f'precision_{class_name}']:.4f}\n")
                f.write(f"   Recall:    {metrics[f'recall_{class_name}']:.4f}\n")
                f.write(f"   F1 Score:  {metrics[f'f1_{class_name}']:.4f}\n")
            
            f.write("\n\n🎯 CONFUSION MATRIX\n")
            f.write("-"*40 + "\n")
            cm = confusion_matrix(self.y_test, self.y_pred)
            f.write("Predicted →\n")
            f.write("True ↓\n")
            for i, class_name in enumerate(self.class_names):
                row_str = f"{class_name}: " + " ".join([f"{x:4d}" for x in cm[i]])
                f.write(row_str + "\n")
        
        print(f"✅ Evaluation report saved to {save_path}")
        
        return metrics
    
    def run_full_evaluation(self):
        """
        Run complete evaluation pipeline
        """
        print("\n" + "="*60)
        print("📊 MODEL EVALUATION PIPELINE")
        print("="*60)
        
        # Calculate metrics
        metrics = self.calculate_basic_metrics()
        
        print("\n📈 Basic Metrics:")
        print(f"   Accuracy:  {metrics['accuracy']:.4f}")
        print(f"   F1 Score:  {metrics['f1_macro']:.4f}")
        print(f"   Precision: {metrics['precision_macro']:.4f}")
        print(f"   Recall:    {metrics['recall_macro']:.4f}")
        
        # Generate plots
        self.plot_confusion_matrix()
        self.plot_classification_report()
        self.plot_roc_curves()
        self.plot_precision_recall_curves()
        self.plot_calibration_curves()
        self.plot_error_analysis()
        
        # Generate report
        self.generate_evaluation_report()
        
        print("\n" + "="*60)
        print("✅ Evaluation Complete!")
        print("="*60)
        
        return metrics

# Standalone execution
if __name__ == "__main__":
    # Test with sample data
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split
    
    # Create sample data
    X, y = make_classification(n_samples=1000, n_features=20, n_classes=3, n_informative=15, random_state=42)
    y = pd.Series(y).map({0: 'Low', 1: 'Medium', 2: 'High'})
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluate
    evaluator = ModelEvaluator(model, X_test, y_test, class_names=['Low', 'Medium', 'High'])
    metrics = evaluator.run_full_evaluation()