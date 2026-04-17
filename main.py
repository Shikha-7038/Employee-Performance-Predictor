"""
Main Execution Script
Runs the complete project pipeline
"""

import os
import sys
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

def create_directories():
    """Create necessary directories"""
    directories = [
        'data/raw',
        'data/processed',
        'notebooks',
        'src',
        'models',
        'outputs/figures',
        'outputs/reports',
        'dashboard',
        'images'
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
    
    print("✅ Directories created successfully")

def run_data_generation():
    """Generate synthetic data"""
    print("\n" + "="*60)
    print("STEP 1: Generating Synthetic Employee Data")
    print("="*60)
    
    from src.data_generator import EmployeeDataGenerator
    generator = EmployeeDataGenerator(n_employees=5000)
    df = generator.generate()
    generator.save(df)
    return df

def run_preprocessing():
    """Run data preprocessing"""
    print("\n" + "="*60)
    print("STEP 2: Data Preprocessing")
    print("="*60)
    
    from src.data_preprocessing import DataPreprocessor
    df = pd.read_csv('data/raw/employee_data_raw.csv')
    preprocessor = DataPreprocessor(df)
    preprocessor.run_full_pipeline()
    preprocessor.df.to_csv('data/processed/employee_data_processed.csv', index=False)
    return preprocessor

def run_eda():
    """Run exploratory data analysis"""
    print("\n" + "="*60)
    print("STEP 3: Exploratory Data Analysis")
    print("="*60)
    
    from src.eda_analysis import EmployeeEDA
    df = pd.read_csv('data/raw/employee_data_raw.csv')
    eda = EmployeeEDA(df)
    rf_imp, mi_imp = eda.run_full_eda()
    return rf_imp, mi_imp

def run_model_training():
    """Train and evaluate models"""
    print("\n" + "="*60)
    print("STEP 4: Model Training")
    print("="*60)
    
    from src.data_preprocessing import DataPreprocessor
    from src.model_training import ModelTrainer
    
    # Load and preprocess data
    df = pd.read_csv('data/raw/employee_data_raw.csv')
    preprocessor = DataPreprocessor(df)
    preprocessor.run_full_pipeline()
    X_train, X_test, y_train, y_test = preprocessor.prepare_for_modeling()
    
    # Train models
    trainer = ModelTrainer(X_train, X_test, y_train, y_test)
    trainer.define_models()
    results = trainer.train_and_evaluate()
    trainer.detailed_report()
    trainer.save_models()
    
    return trainer

def run_shap_analysis():
    """Run SHAP analysis for model interpretability"""
    print("\n" + "="*60)
    print("STEP 5: SHAP Analysis (Model Interpretability)")
    print("="*60)
    
    import joblib
    from src.shap_explainer import SHAPExplainer
    
    # Load model and data
    model = joblib.load('models/best_model.pkl')
    df = pd.read_csv('data/processed/employee_data_processed.csv')
    
    # Prepare data
    X = df.drop(columns=['performance_rating', 'employee_id', 'performance_score'])
    y = df['performance_rating']
    
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Create explainer
    explainer = SHAPExplainer(model, X_train, X_test)
    explainer.create_explainer()
    explainer.calculate_shap_values()
    
    # Generate outputs
    explainer.plot_summary()
    explainer.plot_importance()
    explainer.explain_prediction(sample_idx=0)
    explainer.create_report()
    
    return explainer

def run_dashboard():
    """Launch Streamlit dashboard"""
    print("\n" + "="*60)
    print("STEP 6: Launching Dashboard")
    print("="*60)
    print("\n🚀 Starting Streamlit dashboard...")
    print("📱 Open your browser at http://localhost:8501")
    print("\n⚠️ To stop the dashboard, press Ctrl+C in this terminal")
    
    os.system('streamlit run dashboard/app.py')

def main():
    """Main execution function"""
    print("="*70)
    print("🎯 EMPLOYEE PERFORMANCE PREDICTOR - COMPLETE PIPELINE")
    print("="*70)
    
    # Create directories
    create_directories()
    
    # Ask user what to run
    print("\nWhat would you like to do?")
    print("1. Run Complete Pipeline (Data → EDA → Models → SHAP)")
    print("2. Generate Data Only")
    print("3. Run EDA Only")
    print("4. Train Models Only")
    print("5. Run SHAP Analysis Only")
    print("6. Launch Dashboard")
    print("7. Run Everything + Dashboard")
    
    choice = input("\nEnter your choice (1-7): ").strip()
    
    if choice == '1':
        run_data_generation()
        run_preprocessing()
        run_eda()
        run_model_training()
        run_shap_analysis()
        print("\n✅ Pipeline complete! Check outputs in respective folders.")
        
    elif choice == '2':
        run_data_generation()
        
    elif choice == '3':
        run_eda()
        
    elif choice == '4':
        run_model_training()
        
    elif choice == '5':
        run_shap_analysis()
        
    elif choice == '6':
        run_dashboard()
        
    elif choice == '7':
        run_data_generation()
        run_preprocessing()
        run_eda()
        run_model_training()
        run_shap_analysis()
        run_dashboard()
        
    else:
        print("Invalid choice. Please run again.")
    
    print("\n" + "="*70)
    print("📊 PROJECT COMPLETE!")
    print("="*70)
    print("\n📁 Output files generated:")
    print("   • data/raw/ - Raw synthetic data")
    print("   • data/processed/ - Cleaned and processed data")
    print("   • outputs/figures/ - All visualizations")
    print("   • outputs/reports/ - Performance reports")
    print("   • models/ - Trained model files")
    print("\n🚀 To launch the dashboard:")
    print("   streamlit run dashboard/app.py")
    print("\n💡 For interview preparation, check the interview_questions.md file")

if __name__ == "__main__":
    main()