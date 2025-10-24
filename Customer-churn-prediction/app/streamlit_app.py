import streamlit as st
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

st.set_page_config(
    page_title="Customer Churn Prediction Dashboard",
    page_icon="📊",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
</style>
""", unsafe_allow_html=True)

class ChurnPredictor:
    def __init__(self, api_url="http://localhost:5000"):
        self.api_url = api_url
    
    def check_api_health(self):
        try:
            response = requests.get(f"{self.api_url}/health", timeout=5)
            return response.status_code == 200, response.json() if response.status_code == 200 else None
        except:
            return False, None
    
    def get_analytics(self):
        try:
            response = requests.get(f"{self.api_url}/analytics/summary", timeout=5)
            if response.status_code == 200:
                return response.json()
        except:
            pass
        return None
    
    def predict_single(self, customer_data):
        try:
            response = requests.post(f"{self.api_url}/predict", json=customer_data, timeout=10)
            if response.status_code == 200:
                return True, response.json()
            else:
                return False, f"API Error: {response.status_code}"
        except Exception as e:
            return False, f"Connection Error: {str(e)}"
    
    def predict_batch(self, customers_data):
        try:
            response = requests.post(f"{self.api_url}/batch_predict", json=customers_data, timeout=30)
            if response.status_code == 200:
                return True, response.json()
            else:
                return False, f"API Error: {response.status_code}"
        except Exception as e:
            return False, f"Connection Error: {str(e)}"

def main():
    predictor = ChurnPredictor()
    
    st.markdown('<h1 class="main-header">📊 Customer Churn Prediction Dashboard</h1>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("🔧 System Status")
        api_healthy, health_info = predictor.check_api_health()
        if api_healthy:
            st.success("✅ API Connected")
            if health_info:
                st.info(f"Model: {'Loaded' if health_info.get('model_loaded') else 'Not Loaded'}")
        else:
            st.error("❌ API Not Connected")
            st.info("Ensure backend is running on http://localhost:5000")
        
        st.markdown("---")
        st.header("🎯 Navigation")
        page = st.radio("Go to:", ["Single Prediction", "Batch Prediction", "Analytics Dashboard"])
    
    # Main content
    if page == "Single Prediction":
        show_single_prediction(predictor)
    elif page == "Batch Prediction":
        show_batch_prediction(predictor)
    elif page == "Analytics Dashboard":
        show_analytics_dashboard(predictor)

def show_single_prediction(predictor):
    st.header("👤 Single Customer Prediction")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        with st.form("prediction_form"):
            st.subheader("Customer Information")
            
            # Personal Information
            personal_col1, personal_col2 = st.columns(2)
            with personal_col1:
                customer_id = st.text_input("Customer ID", value="CUST_001")
                gender = st.selectbox("Gender", ["Male", "Female"])
                senior_citizen = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
                partner = st.selectbox("Partner", ["Yes", "No"])
                dependents = st.selectbox("Dependents", ["Yes", "No"])
            
            with personal_col2:
                tenure = st.slider("Tenure (months)", 0, 100, 12)
                monthly_charges = st.number_input("Monthly Charges ($)", 0.0, 200.0, 50.0, 1.0)
                total_charges = st.number_input("Total Charges ($)", 0.0, 10000.0, 600.0, 10.0)
            
            st.subheader("Service Information")
            service_col1, service_col2 = st.columns(2)
            
            with service_col1:
                phone_service = st.selectbox("Phone Service", ["Yes", "No"])
                multiple_lines = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
                internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
                online_security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
                online_backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
            
            with service_col2:
                device_protection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
                tech_support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
                streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
                streaming_movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
            
            st.subheader("Contract & Billing")
            contract_col1, contract_col2 = st.columns(2)
            with contract_col1:
                contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
                paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
            with contract_col2:
                payment_method = st.selectbox("Payment Method", [
                    "Electronic check", "Mailed check", 
                    "Bank transfer (automatic)", "Credit card (automatic)"
                ])
            
            submitted = st.form_submit_button("🚀 Predict Churn Risk", use_container_width=True)
    
    with col2:
        st.subheader("📋 Quick Info")
        st.info("Fill the form and click 'Predict Churn Risk'")
        
        if submitted:
            with st.spinner("Analyzing customer data..."):
                customer_data = {
                    "customerID": customer_id,
                    "gender": gender,
                    "SeniorCitizen": senior_citizen,
                    "Partner": partner,
                    "Dependents": dependents,
                    "tenure": tenure,
                    "PhoneService": phone_service,
                    "MultipleLines": multiple_lines,
                    "InternetService": internet_service,
                    "OnlineSecurity": online_security,
                    "OnlineBackup": online_backup,
                    "DeviceProtection": device_protection,
                    "TechSupport": tech_support,
                    "StreamingTV": streaming_tv,
                    "StreamingMovies": streaming_movies,
                    "Contract": contract,
                    "PaperlessBilling": paperless_billing,
                    "PaymentMethod": payment_method,
                    "MonthlyCharges": monthly_charges,
                    "TotalCharges": total_charges
                }
                
                success, result = predictor.predict_single(customer_data)
                
                if success:
                    display_prediction_results(result)
                else:
                    st.error(f"Prediction failed: {result}")

def display_prediction_results(result):
    st.success("✅ Prediction Completed!")
    
    col1, col2, col3 = st.columns(3)
    
    risk_level = result['risk_level']
    churn_prob = result['churn_probability']
    
    with col1:
        st.metric("Churn Probability", f"{churn_prob:.2%}")
    
    with col2:
        if "High" in risk_level:
            st.error(f"🔴 {risk_level}")
        elif "Medium" in risk_level:
            st.warning(f"🟡 {risk_level}")
        else:
            st.success(f"🟢 {risk_level}")
    
    with col3:
        confidence = result.get('confidence', 'Medium')
        if confidence == "High":
            st.info(f"🟢 {confidence} Confidence")
        elif confidence == "Medium":
            st.info(f"🟡 {confidence} Confidence")
        else:
            st.info(f"🔴 {confidence} Confidence")
    
    # Visual gauge
    fig = go.Figure(go.Indicator(
        mode = "gauge+number+delta",
        value = churn_prob,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "Churn Risk Meter"},
        delta = {'reference': result.get('churn_threshold', 0.5)},
        gauge = {
            'axis': {'range': [0, 1]},
            'bar': {'color': "darkblue"},
            'steps': [
                {'range': [0, 0.3], 'color': "lightgreen"},
                {'range': [0.3, 0.7], 'color': "yellow"},
                {'range': [0.7, 1], 'color': "red"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': result.get('churn_threshold', 0.5)
            }
        }
    ))
    fig.update_layout(height=300)
    st.plotly_chart(fig, use_container_width=True)

def show_batch_prediction(predictor):
    st.header("📊 Batch Customer Prediction")
    
    uploaded_file = st.file_uploader("Choose CSV file", type=['csv'], help="Upload a CSV file with customer data")
    
    if uploaded_file is not None:
        try:
            # Explicitly avoid using pyarrow engine to prevent import errors
            # Reset file pointer to beginning
            uploaded_file.seek(0)
            
            # Read CSV with explicit engine and options to avoid pyarrow
            df = pd.read_csv(
                uploaded_file,
                engine='python',  # Use python engine instead of C or pyarrow
                low_memory=False  # Prevent mixed type inference issues
            )
            
            st.success(f"✅ Successfully loaded {len(df)} customers")
            
            st.subheader("Data Preview")
            st.dataframe(df.head(), use_container_width=True)
            
            if st.button("🚀 Predict All Customers", type="primary"):
                with st.spinner(f"Processing {len(df)} customers..."):
                    customers_data = df.to_dict('records')
                    success, result = predictor.predict_batch(customers_data)
                    
                    if success:
                        display_batch_results(result, df)
                    else:
                        st.error(f"Batch prediction failed: {result}")
                        
        except Exception as e:
            st.error(f"Error reading file: {str(e)}")
            # Provide specific guidance for pyarrow issues
            if "pyarrow" in str(e).lower():
                st.info("💡 PyArrow is not installed. The application will use the standard pandas CSV reader instead. "
                       "For large files, consider:\n"
                       "1. Saving your file as UTF-8 encoded CSV\n"
                       "2. Using a smaller sample for testing\n"
                       "3. Ensuring your CSV format is standard (comma-separated)")

def display_batch_results(result, original_df):
    st.success(f"✅ Batch prediction completed for {result['total_customers']} customers")
    
    # Create results DataFrame
    results_df = pd.DataFrame(result['predictions'])
    
    # Merge with original data
    final_df = original_df.copy()
    final_df['churn_probability'] = results_df['churn_probability']
    final_df['risk_level'] = results_df['risk_level']
    final_df['churn_prediction'] = results_df['churn_prediction']
    
    # Display summary metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Customers", result['total_customers'])
    with col2:
        st.metric("High Risk", result['high_risk_count'])
    with col3:
        st.metric("Medium Risk", result['medium_risk_count'])
    with col4:
        st.metric("Low Risk", result['low_risk_count'])
    
    # Risk distribution chart
    risk_counts = {
        'High Risk': result['high_risk_count'],
        'Medium Risk': result['medium_risk_count'],
        'Low Risk': result['low_risk_count']
    }
    
    fig = px.pie(
        values=list(risk_counts.values()),
        names=list(risk_counts.keys()),
        title="Risk Level Distribution",
        color=list(risk_counts.keys()),
        color_discrete_map={
            'High Risk': '#ff4b4b',
            'Medium Risk': '#ffa500', 
            'Low Risk': '#00cc96'
        }
    )
    st.plotly_chart(fig, use_container_width=True)
    
    # Results table
    st.subheader("Detailed Results")
    st.dataframe(final_df, use_container_width=True)
    
    # Download results
    csv = final_df.to_csv(index=False)
    st.download_button(
        label="📥 Download Results as CSV",
        data=csv,
        file_name=f"churn_predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv"
    )

def show_analytics_dashboard(predictor):
    st.header("📈 Analytics Dashboard")
    
    analytics = predictor.get_analytics()
    
    if not analytics:
        st.warning("No analytics data available.")
        return
    
    # Show real data from DynamoDB
    if 'total_predictions' in analytics:
        # Real data from DynamoDB
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Predictions", analytics['total_predictions'])
        with col2:
            st.metric("High Risk", analytics['risk_distribution']['high_risk'])
        with col3:
            st.metric("Medium Risk", analytics['risk_distribution']['medium_risk'])
        with col4:
            st.metric("Low Risk", analytics['risk_distribution']['low_risk'])
        
        # Charts
        col1, col2 = st.columns(2)
        
        with col1:
            risk_data = analytics['risk_distribution']
            fig_pie = px.pie(
                values=[risk_data['high_risk'], risk_data['medium_risk'], risk_data['low_risk']],
                names=['High Risk', 'Medium Risk', 'Low Risk'],
                title="Risk Distribution (Real Data)",
                color=['High Risk', 'Medium Risk', 'Low Risk'],
                color_discrete_map={
                    'High Risk': '#ff4b4b',
                    'Medium Risk': '#ffa500',
                    'Low Risk': '#00cc96'
                }
            )
            st.plotly_chart(fig_pie, use_container_width=True)
        
        with col2:
            fig_gauge = go.Figure(go.Indicator(
                mode = "gauge+number",
                value = analytics['average_churn_probability'],
                domain = {'x': [0, 1], 'y': [0, 1]},
                title = {'text': "Average Churn Probability"},
                gauge = {
                    'axis': {'range': [0, 1]},
                    'bar': {'color': "darkblue"},
                    'steps': [
                        {'range': [0, 0.3], 'color': "lightgreen"},
                        {'range': [0.3, 0.7], 'color': "yellow"},
                        {'range': [0.7, 1], 'color': "red"}
                    ]
                }
            ))
            fig_gauge.update_layout(height=300)
            st.plotly_chart(fig_gauge, use_container_width=True)
        
        st.info(f"📊 Data Source: {analytics.get('data_source', 'Real Data from DynamoDB')}")
    else:
        # Demo data fallback
        st.info("Showing demo data - make predictions to see real analytics!")
        demo_data = analytics.get('demo_data', {
            "total_predictions": 65,
            "risk_distribution": {"high_risk": 15, "medium_risk": 25, "low_risk": 25},
            "average_churn_probability": 0.42
        })
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Predictions", demo_data['total_predictions'])
        with col2:
            st.metric("High Risk", demo_data['risk_distribution']['high_risk'])
        with col3:
            st.metric("Average Churn", f"{demo_data['average_churn_probability']:.2%}")

if __name__ == "__main__":
    main()