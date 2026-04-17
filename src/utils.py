"""
Utility Functions for Employee Performance Predictor
Common helper functions used across the project
"""

import pandas as pd
import numpy as np
import os
import json
from datetime import datetime
import hashlib
import warnings
warnings.filterwarnings('ignore')

# ==================== FILE HANDLING UTILITIES ====================

def ensure_directory(directory_path):
    """
    Create directory if it doesn't exist
    
    Parameters:
    -----------
    directory_path : str
        Path to directory to create
    
    Returns:
    --------
    bool : True if directory exists/created, False otherwise
    """
    try:
        os.makedirs(directory_path, exist_ok=True)
        return True
    except Exception as e:
        print(f"Error creating directory {directory_path}: {e}")
        return False

def save_dataframe(df, filepath, index=False):
    """
    Save DataFrame to CSV with error handling
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame to save
    filepath : str
        Path to save file
    index : bool
        Whether to save index
    """
    try:
        ensure_directory(os.path.dirname(filepath))
        df.to_csv(filepath, index=index)
        print(f"✅ Data saved to {filepath}")
        return True
    except Exception as e:
        print(f"❌ Error saving data to {filepath}: {e}")
        return False

def load_dataframe(filepath):
    """
    Load DataFrame from CSV with error handling
    
    Parameters:
    -----------
    filepath : str
        Path to load file from
    
    Returns:
    --------
    pd.DataFrame or None
    """
    try:
        df = pd.read_csv(filepath)
        print(f"✅ Data loaded from {filepath} | Shape: {df.shape}")
        return df
    except Exception as e:
        print(f"❌ Error loading data from {filepath}: {e}")
        return None

def save_json(data, filepath):
    """
    Save data as JSON file
    
    Parameters:
    -----------
    data : dict
        Data to save
    filepath : str
        Path to save file
    """
    try:
        ensure_directory(os.path.dirname(filepath))
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=4)
        print(f"✅ JSON saved to {filepath}")
        return True
    except Exception as e:
        print(f"❌ Error saving JSON: {e}")
        return False

def load_json(filepath):
    """
    Load JSON file
    
    Parameters:
    -----------
    filepath : str
        Path to load file from
    
    Returns:
    --------
    dict or None
    """
    try:
        with open(filepath, 'r') as f:
            data = json.load(f)
        print(f"✅ JSON loaded from {filepath}")
        return data
    except Exception as e:
        print(f"❌ Error loading JSON: {e}")
        return None

# ==================== DATA VALIDATION UTILITIES ====================

def validate_data_range(df, column, min_val, max_val):
    """
    Validate that column values are within range
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame to validate
    column : str
        Column name to check
    min_val : float
        Minimum allowed value
    max_val : float
        Maximum allowed value
    
    Returns:
    --------
    dict : Validation results
    """
    if column not in df.columns:
        return {'valid': False, 'message': f"Column '{column}' not found"}
    
    out_of_range = df[(df[column] < min_val) | (df[column] > max_val)]
    
    if len(out_of_range) > 0:
        return {
            'valid': False,
            'message': f"{len(out_of_range)} values out of range [{min_val}, {max_val}]",
            'out_of_range_count': len(out_of_range),
            'out_of_range_samples': out_of_range[column].head(5).tolist()
        }
    else:
        return {
            'valid': True,
            'message': f"All {len(df)} values within range [{min_val}, {max_val}]"
        }

def validate_no_missing(df, columns=None):
    """
    Check for missing values in DataFrame
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame to check
    columns : list
        Specific columns to check (None = all columns)
    
    Returns:
    --------
    dict : Missing values summary
    """
    if columns is None:
        columns = df.columns.tolist()
    
    missing_counts = df[columns].isnull().sum()
    missing_cols = missing_counts[missing_counts > 0]
    
    if len(missing_cols) > 0:
        return {
            'valid': False,
            'message': f"Missing values found in {len(missing_cols)} columns",
            'missing_details': missing_cols.to_dict()
        }
    else:
        return {
            'valid': True,
            'message': "No missing values found"
        }

def validate_unique_values(df, column):
    """
    Check for unique values in a column
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame to check
    column : str
        Column to check for uniqueness
    
    Returns:
    --------
    dict : Uniqueness validation
    """
    if column not in df.columns:
        return {'valid': False, 'message': f"Column '{column}' not found"}
    
    is_unique = df[column].is_unique
    
    if is_unique:
        return {'valid': True, 'message': f"Column '{column}' has all unique values"}
    else:
        duplicates = df[df[column].duplicated()]
        return {
            'valid': False,
            'message': f"Column '{column}' has {len(duplicates)} duplicate values",
            'duplicate_count': len(duplicates)
        }

# ==================== FEATURE ENGINEERING UTILITIES ====================

def create_buckets(df, column, bins, labels=None):
    """
    Create buckets/bins for a continuous variable
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame containing the column
    column : str
        Column to bucket
    bins : list
        Bin edges
    labels : list
        Labels for each bin
    
    Returns:
    --------
    pd.Series : Bucketed values
    """
    if labels is None:
        labels = [f"Bin_{i}" for i in range(len(bins)-1)]
    
    return pd.cut(df[column], bins=bins, labels=labels)

def calculate_percentile_rank(df, column, group_by=None):
    """
    Calculate percentile rank of values
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame
    column : str
        Column to calculate percentile for
    group_by : str or list
        Column(s) to group by before calculating percentile
    
    Returns:
    --------
    pd.Series : Percentile ranks (0-100)
    """
    if group_by:
        return df.groupby(group_by)[column].rank(pct=True) * 100
    else:
        return df[column].rank(pct=True) * 100

def create_interaction_feature(df, col1, col2, operation='multiply', new_name=None):
    """
    Create interaction feature between two columns
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame
    col1 : str
        First column name
    col2 : str
        Second column name
    operation : str
        Operation to perform ('multiply', 'add', 'subtract', 'divide')
    new_name : str
        Name for new feature
    
    Returns:
    --------
    pd.Series : Interaction feature
    """
    if new_name is None:
        new_name = f"{col1}_{operation}_{col2}"
    
    if operation == 'multiply':
        result = df[col1] * df[col2]
    elif operation == 'add':
        result = df[col1] + df[col2]
    elif operation == 'subtract':
        result = df[col1] - df[col2]
    elif operation == 'divide':
        result = df[col1] / (df[col2] + 1e-6)  # Avoid division by zero
    else:
        raise ValueError(f"Unknown operation: {operation}")
    
    return result.rename(new_name)

# ==================== PERFORMANCE METRICS UTILITIES ====================

def calculate_metrics_summary(y_true, y_pred, y_pred_proba=None, classes=None):
    """
    Calculate comprehensive metrics summary
    
    Parameters:
    -----------
    y_true : array-like
        True labels
    y_pred : array-like
        Predicted labels
    y_pred_proba : array-like
        Predicted probabilities
    classes : list
        Class names
    
    Returns:
    --------
    dict : Metrics summary
    """
    from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                                f1_score, confusion_matrix, classification_report)
    
    if classes is None:
        classes = sorted(set(y_true))
    
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision_macro': precision_score(y_true, y_pred, average='macro'),
        'recall_macro': recall_score(y_true, y_pred, average='macro'),
        'f1_macro': f1_score(y_true, y_pred, average='macro'),
        'confusion_matrix': confusion_matrix(y_true, y_pred).tolist(),
        'classification_report': classification_report(y_true, y_pred, output_dict=True)
    }
    
    # Per-class metrics
    for i, cls in enumerate(classes):
        metrics[f'precision_{cls}'] = precision_score(y_true, y_pred, labels=[cls], average='micro')
        metrics[f'recall_{cls}'] = recall_score(y_true, y_pred, labels=[cls], average='micro')
        metrics[f'f1_{cls}'] = f1_score(y_true, y_pred, labels=[cls], average='micro')
    
    return metrics

def print_metrics_table(metrics_dict):
    """
    Print metrics in a formatted table
    
    Parameters:
    -----------
    metrics_dict : dict
        Dictionary of metrics
    """
    print("\n" + "="*60)
    print("MODEL PERFORMANCE METRICS")
    print("="*60)
    
    for model_name, metrics in metrics_dict.items():
        print(f"\n📊 {model_name}")
        print("-"*40)
        print(f"   Accuracy:  {metrics.get('accuracy', 0):.4f}")
        print(f"   F1 Score:  {metrics.get('f1_macro', 0):.4f}")
        print(f"   Precision: {metrics.get('precision_macro', 0):.4f}")
        print(f"   Recall:    {metrics.get('recall_macro', 0):.4f}")

# ==================== LOGGING UTILITIES ====================

class Logger:
    """Simple logger class for tracking pipeline execution"""
    
    def __init__(self, log_file='logs/pipeline.log'):
        self.log_file = log_file
        ensure_directory(os.path.dirname(log_file))
        self.logs = []
    
    def log(self, message, level='INFO'):
        """Log a message"""
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        log_entry = f"[{timestamp}] [{level}] {message}"
        self.logs.append(log_entry)
        
        # Write to file
        with open(self.log_file, 'a') as f:
            f.write(log_entry + '\n')
        
        # Print to console
        print(log_entry)
    
    def info(self, message):
        self.log(message, 'INFO')
    
    def warning(self, message):
        self.log(message, 'WARNING')
    
    def error(self, message):
        self.log(message, 'ERROR')
    
    def success(self, message):
        self.log(message, 'SUCCESS')

# ==================== HASHING UTILITIES ====================

def generate_data_hash(df):
    """
    Generate hash of DataFrame for version tracking
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame to hash
    
    Returns:
    --------
    str : SHA256 hash
    """
    df_string = pd.util.hash_pandas_object(df, index=True).values.tobytes()
    return hashlib.sha256(df_string).hexdigest()

def generate_model_hash(model):
    """
    Generate hash of model for version tracking
    
    Parameters:
    -----------
    model : sklearn model
        Trained model
    
    Returns:
    --------
    str : SHA256 hash
    """
    import pickle
    model_bytes = pickle.dumps(model)
    return hashlib.sha256(model_bytes).hexdigest()

# ==================== DATA PROFILE UTILITIES ====================

def create_data_profile(df):
    """
    Create a comprehensive data profile
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame to profile
    
    Returns:
    --------
    dict : Data profile
    """
    profile = {
        'shape': df.shape,
        'columns': df.columns.tolist(),
        'dtypes': df.dtypes.astype(str).to_dict(),
        'missing_counts': df.isnull().sum().to_dict(),
        'missing_percentages': (df.isnull().sum() / len(df) * 100).to_dict(),
        'numeric_stats': {},
        'categorical_stats': {}
    }
    
    # Numeric columns statistics
    numeric_cols = df.select_dtypes(include=['int64', 'float64']).columns
    for col in numeric_cols:
        profile['numeric_stats'][col] = {
            'min': float(df[col].min()) if not pd.isna(df[col].min()) else None,
            'max': float(df[col].max()) if not pd.isna(df[col].max()) else None,
            'mean': float(df[col].mean()) if not pd.isna(df[col].mean()) else None,
            'median': float(df[col].median()) if not pd.isna(df[col].median()) else None,
            'std': float(df[col].std()) if not pd.isna(df[col].std()) else None
        }
    
    # Categorical columns statistics
    categorical_cols = df.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        value_counts = df[col].value_counts()
        profile['categorical_stats'][col] = {
            'unique_values': df[col].nunique(),
            'top_values': value_counts.head(5).to_dict()
        }
    
    return profile

# ==================== TIME TRACKING UTILITIES ====================

import time
from contextlib import contextmanager

@contextmanager
def track_time(operation_name, logger=None):
    """
    Context manager to track execution time
    
    Parameters:
    -----------
    operation_name : str
        Name of the operation being timed
    logger : Logger
        Logger instance
    
    Usage:
    ------
    with track_time("Data Loading"):
        # code to time
    """
    start_time = time.time()
    yield
    elapsed_time = time.time() - start_time
    
    message = f"{operation_name} completed in {elapsed_time:.2f} seconds"
    if logger:
        logger.info(message)
    else:
        print(f"⏱️ {message}")

# ==================== RANDOM SEED UTILITIES ====================

def set_random_seed(seed=42):
    """
    Set random seed for reproducibility across libraries
    
    Parameters:
    -----------
    seed : int
        Random seed value
    """
    import random
    import numpy as np
    
    random.seed(seed)
    np.random.seed(seed)
    
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except ImportError:
        pass
    
    print(f"🎲 Random seed set to {seed}")

# ==================== TEST FUNCTION ====================

if __name__ == "__main__":
    # Test utilities
    print("Testing utilities...")
    
    # Test directory creation
    ensure_directory("test_dir")
    
    # Test logger
    logger = Logger("logs/test.log")
    logger.info("Testing logger")
    logger.success("Test successful")
    
    # Test random seed
    set_random_seed(42)
    
    print("✅ All utilities tested successfully!")