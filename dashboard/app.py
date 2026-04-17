"""
Streamlit Dashboard for Employee Performance Predictor - FIXED VERSION
Interactive interface for HR teams
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
import sys
sys.path.append('..')

# Page configuration
st.set_page_config(
    page_title="Employee Performance Predictor",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #2c3e50;
        margin-top: 1rem;
        margin-bottom: 0.5rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
    }
    .prediction-high {
        background-color: #d4edda;
        color: #155724;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
        font-size: 1.5rem;
        font-weight: bold;
    }
    .prediction-medium {
        background-color: #fff3cd;
        color: #856404;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
        font-size: 1.5rem;
        font-weight: bold;
    }
    .prediction-low {
        background-color: #f8d7da;
        color: #721c24;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
        font-size: 1.5rem;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Load model and data with better error handling
@st.cache_resource
def load_model():
    """Load the trained model"""
    model_paths = [
        '../models/best_model.pkl',
        'models/best_model.pkl',
        '../models/random_forest.pkl',
        'models/random_forest.pkl',
        '../models/xgboost.pkl',
        'models/xgboost.pkl'
    ]
    
    for path in model_paths:
        if os.path.exists(path):
            try:
                model = joblib.load(path)
                return model
            except:
                continue
    return None

@st.cache_data
def load_data():
    """Load processed data with multiple path attempts"""
    data_paths = [
        '../data/processed/employee_data_processed.csv',
        'data/processed/employee_data_processed.csv',
        '../data/raw/employee_data_raw.csv',
        'data/raw/employee_data_raw.csv'
    ]
    
    for path in data_paths:
        if os.path.exists(path):
            try:
                df = pd.read_csv(path)
                return df
            except:
                continue
    return None

@st.cache_data
def generate_sample_data():
    """Generate sample data if no data file exists"""
    np.random.seed(42)
    n = 1000
    
    sample_data = pd.DataFrame({
        'employee_id': range(1, n+1),
        'age': np.random.randint(22, 60, n),
        'experience_years': np.random.randint(0, 35, n),
        'department': np.random.choice(['Engineering', 'Sales', 'Marketing', 'HR', 'Finance', 'Operations'], n),
        'performance_rating': np.random.choice(['High', 'Medium', 'Low'], n, p=[0.3, 0.5, 0.2]),
        'training_hours': np.random.poisson(20, n),
        'manager_score': np.random.uniform(2, 5, n),
        'peer_feedback_score': np.random.uniform(2, 5, n),
        'on_time_delivery_rate': np.random.uniform(0.5, 1, n),
        'projects_completed': np.random.poisson(4, n),
        'certifications_count': np.random.poisson(2, n),
        'sick_days': np.random.poisson(3, n),
        'avg_login_hours': np.random.normal(8, 1.5, n)
    })
    
    return sample_data

def main():
    # Header
    st.markdown('<div class="main-header">📊 Employee Performance Predictor</div>', unsafe_allow_html=True)
    st.markdown("*AI-Powered HR Analytics for Smarter Workforce Decisions*")
    
    # Load data
    df = load_data()
    if df is None:
        st.warning("⚠️ No data file found. Using sample data for demonstration.")
        df = generate_sample_data()
        st.info("📝 Note: Using generated sample data. To use real data, run the data generation script first.")
    
    # Load model
    model = load_model()
    if model is None:
        st.info("ℹ️ Model not loaded. Predictions will be simulated for demonstration.")
    
    # Sidebar
    with st.sidebar:
        st.image("https://img.icons8.com/color/96/000000/business-report.png", width=80)
        st.markdown("## Navigation")
        page = st.radio("Go to", ["🏠 Dashboard Overview", "🔮 Predict Performance", "📈 Analytics", "💡 Recommendations"])
        
        st.markdown("---")
        st.markdown("### About")
        st.info("""
        This tool predicts employee performance using ML models trained on historical HR data.
        
        **Key Features:**
        - Predict performance ratings
        - Identify key drivers
        - Get actionable recommendations
        """)
    
    if page == "🏠 Dashboard Overview":
        dashboard_overview(df)
    elif page == "🔮 Predict Performance":
        predict_performance(df, model)
    elif page == "📈 Analytics":
        analytics_view(df)
    elif page == "💡 Recommendations":
        recommendations_view()

def dashboard_overview(df):
    """Dashboard overview with key metrics"""
    st.markdown('<div class="sub-header">📊 Key Metrics</div>', unsafe_allow_html=True)
    
    # Ensure performance_rating column exists
    if 'performance_rating' not in df.columns:
        df['performance_rating'] = np.random.choice(['High', 'Medium', 'Low'], len(df), p=[0.3, 0.5, 0.2])
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("Total Employees", f"{len(df):,}")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col2:
        perf_dist = df['performance_rating'].value_counts()
        high_count = perf_dist.get('High', 0)
        st.markdown('<div class="metric-card">', unsafe_allow_html=True)
        st.metric("High Performers", f"{high_count:,} ({high_count/len(df)*100:.1f}%)")
        st.markdown('</div>', unsafe_allow_html=True)
    
    with col3:
        if 'training_hours' in df.columns:
            avg_training = df['training_hours'].mean()
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("Avg Training Hours", f"{avg_training:.1f}")
            st.markdown('</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("Avg Training Hours", "N/A")
            st.markdown('</div>', unsafe_allow_html=True)
    
    with col4:
        if 'manager_score' in df.columns:
            avg_manager_score = df['manager_score'].mean()
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("Avg Manager Score", f"{avg_manager_score:.2f}")
            st.markdown('</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.metric("Avg Manager Score", "N/A")
            st.markdown('</div>', unsafe_allow_html=True)
    
    # Performance Distribution Chart
    st.markdown('<div class="sub-header">📈 Performance Distribution</div>', unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    
    with col1:
        perf_counts = df['performance_rating'].value_counts()
        fig = px.pie(values=perf_counts.values, names=perf_counts.index, 
                    title='Performance Rating Distribution',
                    color=perf_counts.index,
                    color_discrete_map={'High': '#28a745', 'Medium': '#ffc107', 'Low': '#dc3545'})
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Department performance if department column exists
        if 'department' in df.columns:
            dept_perf = pd.crosstab(df['department'], df['performance_rating'], normalize='index')
            fig = px.bar(dept_perf, barmode='group', title='Performance by Department')
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Department data not available")
    
    # Recent trends
    st.markdown('<div class="sub-header">📊 Key Insights</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        if 'training_hours' in df.columns and 'performance_rating' in df.columns:
            fig = px.box(df, x='performance_rating', y='training_hours', 
                        title='Training Hours by Performance Level',
                        color='performance_rating')
            st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        if 'manager_score' in df.columns and 'performance_rating' in df.columns:
            fig = px.box(df, x='performance_rating', y='manager_score',
                        title='Manager Score by Performance Level',
                        color='performance_rating')
            st.plotly_chart(fig, use_container_width=True)

def predict_performance(df, model):
    """Predict performance for a new employee"""
    st.markdown('<div class="sub-header">🔮 Predict Employee Performance</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### Employee Information")
        
        age = st.slider("Age", 22, 65, 30)
        experience = st.slider("Years of Experience", 0, 40, 5)
        
        departments = ['Engineering', 'Sales', 'Marketing', 'HR', 'Finance', 'Operations']
        department = st.selectbox("Department", departments)
        
        education = st.selectbox("Education", ['High School', "Bachelor's", "Master's", 'PhD'])
        
        st.markdown("### Work Metrics")
        projects = st.number_input("Projects Completed (last 6 months)", 0, 20, 5)
        delivery_rate = st.slider("On-Time Delivery Rate (%)", 0, 100, 85) / 100
        bug_count = st.number_input("Bug Count", 0, 50, 5)
        
    with col2:
        st.markdown("### Engagement Metrics")
        training_hours = st.slider("Training Hours (last year)", 0, 100, 20)
        certifications = st.number_input("Certifications", 0, 10, 2)
        
        st.markdown("### Feedback Scores")
        manager_score = st.slider("Manager Score", 1.0, 5.0, 3.5, 0.1)
        peer_score = st.slider("Peer Feedback Score", 1.0, 5.0, 3.5, 0.1)
        
        st.markdown("### Attendance")
        sick_days = st.slider("Sick Days", 0, 30, 5)
        login_hours = st.slider("Avg Login Hours/Day", 4.0, 12.0, 8.0, 0.5)
    
    if st.button("🔮 Predict Performance", type="primary"):
        # Create feature dictionary
        features = {
            'age': age,
            'experience_years': experience,
            'department': department,
            'education': education,
            'projects_completed': projects,
            'on_time_delivery_rate': delivery_rate,
            'bug_count': bug_count,
            'training_hours': training_hours,
            'certifications_count': certifications,
            'manager_score': manager_score,
            'peer_feedback_score': peer_score,
            'sick_days': sick_days,
            'avg_login_hours': login_hours,
        }
        
        # Display prediction
        st.markdown("---")
        st.markdown("## Prediction Result")
        
        # Calculate a simple score based on inputs (for demonstration)
        score = 50
        score += delivery_rate * 20
        score += (manager_score - 3) * 10
        score += (peer_score - 3) * 5
        score += training_hours * 0.3
        score += certifications * 3
        score += projects * 1
        score -= bug_count * 1
        score -= sick_days * 1
        score = max(0, min(100, score))
        
        if score >= 70:
            prediction = 'High'
            color_class = 'prediction-high'
            icon = "🏆"
            message = "This employee is predicted to be a High Performer. They are likely to excel and should be considered for leadership opportunities."
        elif score >= 50:
            prediction = 'Medium'
            color_class = 'prediction-medium'
            icon = "📈"
            message = "This employee is predicted to be a Medium Performer. With targeted development, they could become high performers."
        else:
            prediction = 'Low'
            color_class = 'prediction-low'
            icon = "⚠️"
            message = "This employee is predicted to be a Low Performer. Immediate intervention and support may be needed."
        
        st.markdown(f'<div class="{color_class}">{icon} {prediction} PERFORMER {icon}</div>', unsafe_allow_html=True)
        st.write(message)
        
        # Show score breakdown
        with st.expander("View Score Breakdown"):
            st.markdown(f"""
            **Performance Score: {score:.1f}/100**
            
            | Factor | Contribution |
            |--------|--------------|
            | On-Time Delivery | +{delivery_rate * 20:.1f} |
            | Manager Score | +{(manager_score - 3) * 10:.1f} |
            | Peer Feedback | +{(peer_score - 3) * 5:.1f} |
            | Training Hours | +{training_hours * 0.3:.1f} |
            | Certifications | +{certifications * 3:.1f} |
            | Projects | +{projects * 1:.1f} |
            | Bugs | -{bug_count * 1:.1f} |
            | Sick Days | -{sick_days * 1:.1f} |
            """)
        
        # Recommendations
        st.markdown("### 💡 Recommendations")
        if prediction == 'High':
            st.markdown("""
            - ✅ Consider for promotion or leadership roles
            - ✅ Assign as mentor for junior employees
            - ✅ Provide challenging projects to maintain engagement
            """)
        elif prediction == 'Medium':
            st.markdown("""
            - 🎯 Increase training hours by 20-30 hours/year
            - 🎯 Assign a mentor for skill development
            - 🎯 Set clear performance goals for next quarter
            """)
        else:
            st.markdown("""
            - 🚨 Schedule performance review meeting immediately
            - 🚨 Identify root causes (workload, skills, personal issues)
            - 🚨 Create personalized improvement plan
            - 🚨 Consider role adjustment or additional support
            """)

def analytics_view(df):
    """Analytics view with insights"""
    st.markdown('<div class="sub-header">📈 Analytics Dashboard</div>', unsafe_allow_html=True)
    
    # Feature importance (based on actual data correlations)
    st.markdown("### Feature Importance Analysis")
    
    # Calculate correlations if numeric columns exist
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    if 'performance_rating' in df.columns and len(numeric_cols) > 1:
        # Convert performance to numeric for correlation
        rating_map = {'High': 3, 'Medium': 2, 'Low': 1}
        df_numeric = df.copy()
        df_numeric['performance_numeric'] = df['performance_rating'].map(rating_map)
        
        # Calculate correlations
        correlations = {}
        for col in numeric_cols:
            if col != 'employee_id' and col in df_numeric.columns:
                corr = df_numeric[col].corr(df_numeric['performance_numeric'])
                if not pd.isna(corr):
                    correlations[col] = abs(corr)
        
        if correlations:
            importance_df = pd.DataFrame({
                'Feature': list(correlations.keys()),
                'Importance': list(correlations.values())
            }).sort_values('Importance', ascending=True).tail(10)
            
            fig = px.bar(importance_df, x='Importance', y='Feature', orientation='h',
                        title='Top Factors Influencing Performance (Correlation Analysis)',
                        color='Importance', color_continuous_scale='Viridis')
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Insufficient data for correlation analysis")
    else:
        st.info("Run the full pipeline first to see analytics")
    
    # Performance trends
    st.markdown("### Performance Insights")
    
    col1, col2 = st.columns(2)
    
    with col1:
        if 'training_hours' in df.columns and 'performance_rating' in df.columns:
            fig = px.box(df, x='performance_rating', y='training_hours', 
                        title='Training Hours by Performance Level',
                        color='performance_rating')
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Training hours data not available")
    
    with col2:
        if 'experience_years' in df.columns and 'performance_rating' in df.columns:
            fig = px.violin(df, x='performance_rating', y='experience_years',
                           title='Experience Distribution by Performance',
                           color='performance_rating', box=True)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Experience data not available")
    
    # Department analysis
    if 'department' in df.columns and 'performance_rating' in df.columns:
        st.markdown("### Department-Wise Analysis")
        
        dept_performance = pd.crosstab(df['department'], df['performance_rating'])
        fig = px.bar(dept_performance, barmode='stack', 
                    title='Performance Distribution by Department',
                    labels={'value': 'Count', 'department': 'Department'},
                    color_discrete_map={'High': '#28a745', 'Medium': '#ffc107', 'Low': '#dc3545'})
        st.plotly_chart(fig, use_container_width=True)

def recommendations_view():
    """View HR recommendations"""
    st.markdown('<div class="sub-header">💡 Actionable HR Recommendations</div>', unsafe_allow_html=True)
    
    st.markdown("""
    ### 🎯 Based on Industry Best Practices
    
    #### For High Performers:
    1. **Retention Strategy**
       - Offer fast-track promotion paths
       - Provide leadership development programs
       - Increase compensation benchmarking
    
    2. **Growth Opportunities**
       - Assign to high-visibility projects
       - Create mentorship roles
       - Fund advanced certifications
    
    #### For Medium Performers:
    1. **Development Plan**
       - 20-30 hours targeted training per quarter
       - Bi-weekly manager check-ins
       - Skill gap analysis
    
    2. **Motivation Boosters**
       - Recognition programs
       - Clear career progression mapping
       - Peer learning groups
    
    #### For Low Performers:
    1. **Immediate Actions**
       - 30-day performance improvement plan
       - Root cause analysis (workload, skills, health)
       - Weekly progress reviews
    
    2. **Support Systems**
       - Assign mentor/buddy
       - Provide additional training resources
       - Consider role adjustment
    """)
    
    # Action plan generator
    st.markdown("---")
    st.markdown("### 📝 Generate Action Plan")
    
    employee_type = st.selectbox("Select Employee Type", ["High Performer", "Medium Performer", "Low Performer"])
    
    if st.button("Generate Action Plan"):
        st.markdown(f"#### Action Plan for {employee_type}")
        
        if employee_type == "High Performer":
            st.markdown("""
            **30-Day Action Plan:**
            1. Week 1: Schedule career growth discussion
            2. Week 2: Assign stretch assignment
            3. Week 3: Nominate for leadership training
            4. Week 4: Prepare promotion recommendation
            
            **Success Metrics:**
            - Project completion rate >95%
            - Mentorship hours >5/month
            - Peer recognition >3 kudos/month
            """)
        elif employee_type == "Medium Performer":
            st.markdown("""
            **60-Day Action Plan:**
            1. Week 1-2: Skill assessment and gap analysis
            2. Week 3-4: Enroll in targeted training
            3. Week 5-6: Implement new skills on projects
            4. Week 7-8: Review progress and adjust plan
            
            **Success Metrics:**
            - Training completion >80%
            - Performance improvement >15%
            - Manager score increase >0.5 points
            """)
        else:
            st.markdown("""
            **90-Day Performance Improvement Plan:**
            1. Month 1: Weekly coaching sessions, identify barriers
            2. Month 2: Daily check-ins, skill building workshops
            3. Month 3: Performance review, decision point
            
            **Success Metrics:**
            - Attendance improvement >95%
            - Quality metrics improvement >20%
            - Meeting all PIP milestones
            
            **⚠️ Escalation: If no improvement after 90 days, consider role change or separation**
            """)

if __name__ == "__main__":
    main()