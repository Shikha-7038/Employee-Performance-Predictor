"""
Synthetic HR Data Generator
Creates realistic employee performance dataset
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

np.random.seed(42)  # For reproducibility

class EmployeeDataGenerator:
    def __init__(self, n_employees=5000):
        self.n_employees = n_employees
        
    def generate(self):
        """Generate complete employee dataset"""
        data = {
            # Demographics
            'employee_id': range(1, self.n_employees + 1),
            'age': np.random.randint(22, 65, self.n_employees),
            'gender': np.random.choice(['Male', 'Female', 'Other'], self.n_employees, p=[0.48, 0.48, 0.04]),
            'education': np.random.choice(
                ['High School', 'Bachelor\'s', 'Master\'s', 'PhD'], 
                self.n_employees, 
                p=[0.15, 0.45, 0.30, 0.10]
            ),
            
            # Role Context
            'department': np.random.choice(
                ['Engineering', 'Sales', 'Marketing', 'HR', 'Finance', 'Operations'],
                self.n_employees,
                p=[0.30, 0.20, 0.15, 0.10, 0.15, 0.10]
            ),
            'job_level': np.random.choice(['Junior', 'Mid', 'Senior', 'Lead', 'Manager'], 
                                           self.n_employees, p=[0.25, 0.35, 0.25, 0.10, 0.05]),
            'experience_years': np.random.randint(0, 40, self.n_employees),
            'manager_tenure_years': np.random.randint(0, 15, self.n_employees),
            
            # Work Signals
            'projects_completed': np.random.poisson(3, self.n_employees),
            'avg_task_delay_days': np.abs(np.random.normal(2, 3, self.n_employees)),
            'on_time_delivery_rate': np.random.beta(8, 2, self.n_employees),
            
            # Quality Metrics
            'bug_count': np.random.poisson(5, self.n_employees),
            'code_review_score': np.random.uniform(1, 5, self.n_employees),
            'qa_defect_density': np.random.exponential(0.5, self.n_employees),
            
            # Productivity
            'story_points_completed': np.random.poisson(20, self.n_employees),
            'billable_hours_ratio': np.random.uniform(0.4, 1.0, self.n_employees),
            
            # Engagement
            'training_hours': np.random.poisson(20, self.n_employees),
            'certifications_count': np.random.poisson(2, self.n_employees),
            'hackathons_participated': np.random.poisson(1, self.n_employees),
            
            # Attendance
            'sick_days': np.random.poisson(3, self.n_employees),
            'unplanned_absences': np.random.poisson(2, self.n_employees),
            'avg_login_hours': np.random.normal(8.5, 1.5, self.n_employees),
            
            # Feedback
            'peer_feedback_score': np.random.uniform(1, 5, self.n_employees),
            'manager_score': np.random.uniform(1, 5, self.n_employees),
            'kudos_count': np.random.poisson(3, self.n_employees),
            
            # HR Signals
            'promotions_last_2_years': np.random.poisson(0.5, self.n_employees),
            'salary_percentile': np.random.uniform(0, 100, self.n_employees),
        }
        
        df = pd.DataFrame(data)
        
        # Add realistic correlations
        df = self._add_correlations(df)
        
        # Generate target variable (performance rating)
        df['performance_score'] = self._calculate_performance_score(df)
        df['performance_rating'] = pd.cut(
            df['performance_score'], 
            bins=[0, 40, 70, 100], 
            labels=['Low', 'Medium', 'High']
        )
        
        return df
    
    def _add_correlations(self, df):
        """Add realistic correlations between features"""
        # More experience → higher salary percentile
        df['salary_percentile'] = df['salary_percentile'] + df['experience_years'] * 0.5
        df['salary_percentile'] = df['salary_percentile'].clip(0, 100)
        
        # More training → better review scores
        df['code_review_score'] = df['code_review_score'] + df['training_hours'] * 0.02
        df['code_review_score'] = df['code_review_score'].clip(1, 5)
        
        # Higher delivery rate → better manager score
        df['manager_score'] = df['manager_score'] + df['on_time_delivery_rate'] * 0.5
        df['manager_score'] = df['manager_score'].clip(1, 5)
        
        return df
    
    def _calculate_performance_score(self, df):
        """Calculate performance score based on multiple factors"""
        score = 50  # Base score
        
        # Positive factors
        score += df['on_time_delivery_rate'] * 15
        score += (df['code_review_score'] - 3) * 5
        score += df['projects_completed'] * 1
        score += df['certifications_count'] * 3
        score += df['training_hours'].clip(0, 30) * 0.5
        score += (df['manager_score'] - 3) * 8
        score += (df['peer_feedback_score'] - 3) * 5
        
        # Negative factors
        score -= df['avg_task_delay_days'].clip(0, 20) * 1.5
        score -= df['bug_count'] * 1
        score -= df['sick_days'] * 1
        score -= df['unplanned_absences'] * 1.5
        
        # Add random noise
        score += np.random.normal(0, 5, self.n_employees)
        
        return score.clip(0, 100)
    
    def save(self, df, path='data/raw/employee_data_raw.csv'):
        """Save dataset to CSV"""
        import os
        os.makedirs(os.path.dirname(path), exist_ok=True)
        df.to_csv(path, index=False)
        print(f"✅ Dataset saved to {path}")
        print(f"📊 Shape: {df.shape}")
        print(f"📈 Performance distribution:\n{df['performance_rating'].value_counts()}")
        return df

# Run this file directly to generate data
if __name__ == "__main__":
    print("🚀 Generating synthetic employee data...")
    generator = EmployeeDataGenerator(n_employees=5000)
    df = generator.generate()
    generator.save(df)
    print("\n✅ Data generation complete!")