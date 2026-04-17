"""
Quick Fix Script - Run this first if you get NaN errors
"""

import pandas as pd
import numpy as np
import os

def fix_existing_data():
    """Clean existing data files"""
    print("🔧 Fixing existing data files...")
    
    # Check if raw data exists
    if os.path.exists('data/raw/employee_data_raw.csv'):
        print("📁 Loading raw data...")
        df = pd.read_csv('data/raw/employee_data_raw.csv')
        
        # Fill any NaN values
        print("   Filling missing values...")
        df = df.fillna({
            'avg_task_delay_days': 0,
            'bug_count': 0,
            'training_hours': 0,
            'sick_days': 0,
            'unplanned_absences': 0,
            'kudos_count': 0,
            'promotions_last_2_years': 0
        })
        
        # Fill categorical with mode
        for col in df.select_dtypes(include=['object']).columns:
            if df[col].isnull().any():
                df[col].fillna(df[col].mode()[0] if len(df[col].mode()) > 0 else 'Unknown', inplace=True)
        
        # Save cleaned data
        df.to_csv('data/raw/employee_data_raw.csv', index=False)
        print("   ✅ Raw data cleaned!")
    
    # Check if processed data exists
    if os.path.exists('data/processed/employee_data_processed.csv'):
        print("📁 Loading processed data...")
        df_proc = pd.read_csv('data/processed/employee_data_processed.csv')
        
        # Fill any NaN values
        df_proc = df_proc.fillna(0)
        df_proc.to_csv('data/processed/employee_data_processed.csv', index=False)
        print("   ✅ Processed data cleaned!")
    
    print("\n✅ All data files fixed!")

def run_quick_test():
    """Quick test to verify data is clean"""
    print("\n" + "="*50)
    print("Running Quick Test...")
    print("="*50)
    
    # Load and test data
    if os.path.exists('data/processed/employee_data_processed.csv'):
        df = pd.read_csv('data/processed/employee_data_processed.csv')
    elif os.path.exists('data/raw/employee_data_raw.csv'):
        df = pd.read_csv('data/raw/employee_data_raw.csv')
    else:
        print("❌ No data files found! Please run data generation first.")
        return False
    
    print(f"📊 Data shape: {df.shape}")
    print(f"📊 NaN count: {df.isnull().sum().sum()}")
    
    if df.isnull().sum().sum() > 0:
        print("⚠️ Still have NaN values!")
        print("NaN columns:", df.columns[df.isnull().any()].tolist())
        return False
    else:
        print("✅ Data is clean! Ready for training.")
        return True

if __name__ == "__main__":
    fix_existing_data()
    run_quick_test()
    
    print("\n" + "="*50)
    print("Now run: python main.py")
    print("="*50)