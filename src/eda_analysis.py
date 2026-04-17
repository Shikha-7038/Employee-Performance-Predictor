"""
Exploratory Data Analysis (EDA)
Visualizations and statistical analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

class EmployeeEDA:
    def __init__(self, df):
        self.df = df
        self.set_style()
        
    def set_style(self):
        """Set plotting style"""
        plt.style.use('seaborn-v0_8-darkgrid')
        sns.set_palette("husl")
        
    def basic_info(self):
        """Print basic dataset information"""
        print("=" * 60)
        print("📊 BASIC DATASET INFORMATION")
        print("=" * 60)
        print(f"Shape: {self.df.shape}")
        print(f"\nColumns: {self.df.columns.tolist()}")
        print(f"\nData Types:\n{self.df.dtypes}")
        print(f"\nMissing Values:\n{self.df.isnull().sum()}")
        print(f"\nBasic Statistics:\n{self.df.describe()}")
        
    def target_distribution(self, save_path='outputs/figures/target_distribution.png'):
        """Analyze target variable distribution"""
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # Count plot
        self.df['performance_rating'].value_counts().plot(kind='bar', ax=axes[0], color=['green', 'orange', 'red'])
        axes[0].set_title('Performance Rating Distribution', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Rating')
        axes[0].set_ylabel('Count')
        
        # Pie chart
        self.df['performance_rating'].value_counts().plot(kind='pie', ax=axes[1], autopct='%1.1f%%')
        axes[1].set_title('Performance Rating Proportions', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"✅ Target distribution plot saved to {save_path}")
        
    def numerical_distributions(self, save_path='outputs/figures/numerical_distributions.png'):
        """Plot distributions of numerical features"""
        numerical_cols = self.df.select_dtypes(include=['int64', 'float64']).columns[:9]  # Top 9
        
        fig, axes = plt.subplots(3, 3, figsize=(15, 12))
        axes = axes.flatten()
        
        for idx, col in enumerate(numerical_cols):
            self.df[col].hist(bins=30, ax=axes[idx], edgecolor='black', alpha=0.7)
            axes[idx].set_title(f'Distribution of {col}', fontsize=10)
            axes[idx].set_xlabel(col)
            axes[idx].set_ylabel('Frequency')
        
        # Hide empty subplots
        for idx in range(len(numerical_cols), 9):
            axes[idx].set_visible(False)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"✅ Numerical distributions saved to {save_path}")
        
    def correlation_analysis(self, save_path='outputs/figures/correlation_matrix.png'):
        """Correlation matrix and heatmap"""
        # Select numerical columns
        numerical_cols = self.df.select_dtypes(include=['int64', 'float64']).columns
        corr_matrix = self.df[numerical_cols].corr()
        
        # Filter high correlations with target
        if 'performance_score' in corr_matrix.columns:
            target_corr = corr_matrix['performance_score'].sort_values(ascending=False)
            print("\n🔗 Top correlations with Performance Score:")
            print(target_corr.head(15))
        
        # Plot heatmap
        plt.figure(figsize=(14, 10))
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        sns.heatmap(corr_matrix, mask=mask, cmap='coolwarm', center=0, 
                    annot=False, fmt='.2f', square=True, linewidths=0.5)
        plt.title('Feature Correlation Matrix', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"✅ Correlation matrix saved to {save_path}")
        
    def performance_by_category(self, save_path='outputs/figures/performance_by_category.png'):
        """Analyze performance across categorical variables"""
        categorical_cols = self.df.select_dtypes(include=['object']).columns
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()
        
        for idx, col in enumerate(categorical_cols[:6]):  # Top 6 categorical
            # Create cross tabulation
            cross_tab = pd.crosstab(self.df[col], self.df['performance_rating'], normalize='index')
            cross_tab.plot(kind='bar', ax=axes[idx], stacked=True, colormap='RdYlGn')
            axes[idx].set_title(f'Performance by {col}', fontsize=12, fontweight='bold')
            axes[idx].set_xlabel(col)
            axes[idx].set_ylabel('Proportion')
            axes[idx].legend(title='Rating')
            axes[idx].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"✅ Category analysis saved to {save_path}")
        
    def feature_importance_ranking(self, save_path='outputs/figures/feature_ranking.png'):
        """Rank features using multiple methods"""
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.feature_selection import mutual_info_classif
        
        # Prepare data
        X = self.df.select_dtypes(include=['int64', 'float64']).drop(['employee_id', 'performance_score'], axis=1)
        y = self.df['performance_rating']
        
        # Random Forest Importance
        rf = RandomForestClassifier(n_estimators=100, random_state=42)
        rf.fit(X.fillna(0), y)
        rf_importance = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
        
        # Mutual Information
        mi_scores = mutual_info_classif(X.fillna(0), y)
        mi_importance = pd.Series(mi_scores, index=X.columns).sort_values(ascending=False)
        
        # Plot
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        rf_importance.head(15).plot(kind='barh', ax=axes[0], color='steelblue')
        axes[0].set_title('Random Forest Feature Importance', fontsize=12, fontweight='bold')
        axes[0].set_xlabel('Importance')
        
        mi_importance.head(15).plot(kind='barh', ax=axes[1], color='coral')
        axes[1].set_title('Mutual Information Scores', fontsize=12, fontweight='bold')
        axes[1].set_xlabel('Information Gain')
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
        print(f"✅ Feature ranking saved to {save_path}")
        
        return rf_importance, mi_importance
        
    def create_interactive_dashboard(self, save_path='outputs/figures/interactive_dashboard.html'):
        """Create interactive Plotly dashboard"""
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Performance Distribution', 'Training Hours vs Performance',
                           'Department Performance', 'Experience vs Performance'),
            specs=[[{'type': 'pie'}, {'type': 'scatter'}],
                   [{'type': 'box'}, {'type': 'scatter'}]]
        )
        
        # Performance Distribution
        perf_counts = self.df['performance_rating'].value_counts()
        fig.add_trace(go.Pie(labels=perf_counts.index, values=perf_counts.values), row=1, col=1)
        
        # Training Hours vs Performance
        for rating in ['High', 'Medium', 'Low']:
            subset = self.df[self.df['performance_rating'] == rating]
            fig.add_trace(go.Scatter(x=subset['training_hours'], y=subset['performance_score'],
                                    mode='markers', name=rating, marker=dict(size=5)), row=1, col=2)
        
        # Department Performance
        dept_perf = pd.crosstab(self.df['department'], self.df['performance_rating'], normalize='index')
        for rating in ['High', 'Medium', 'Low']:
            fig.add_trace(go.Box(y=dept_perf[rating], name=rating), row=2, col=1)
        
        # Experience vs Performance
        fig.add_trace(go.Scatter(x=self.df['experience_years'], y=self.df['performance_score'],
                                mode='markers', marker=dict(color=self.df['age'], colorscale='Viridis', showscale=True),
                                text=self.df['department']), row=2, col=2)
        
        fig.update_layout(height=800, showlegend=True, title_text="Employee Performance Dashboard")
        fig.write_html(save_path)
        print(f"✅ Interactive dashboard saved to {save_path}")
        
    def run_full_eda(self):
        """Run complete EDA pipeline"""
        print("=" * 60)
        print("📈 STARTING EXPLORATORY DATA ANALYSIS")
        print("=" * 60)
        
        self.basic_info()
        self.target_distribution()
        self.numerical_distributions()
        self.correlation_analysis()
        self.performance_by_category()
        rf_imp, mi_imp = self.feature_importance_ranking()
        self.create_interactive_dashboard()
        
        print("\n" + "=" * 60)
        print("✅ EDA COMPLETE! Check 'outputs/figures/' for all visualizations")
        print("=" * 60)
        
        return rf_imp, mi_imp

# Standalone execution
if __name__ == "__main__":
    import os
    os.makedirs('outputs/figures', exist_ok=True)
    
    # Load data
    df = pd.read_csv('data/raw/employee_data_raw.csv')
    print(f"📁 Loaded {df.shape[0]} records")
    
    # Run EDA
    eda = EmployeeEDA(df)
    eda.run_full_eda()