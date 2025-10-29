import streamlit as st
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import numpy as np  # Always import numpy since it's in requirements

# Try to import SHAP packages, but handle if they're not available
try:
    import shap
    import streamlit_shap
    st_shap = streamlit_shap.st_shap
    SHAP_AVAILABLE = True
except ImportError:
    shap = None
    st_shap = None
    SHAP_AVAILABLE = False
    # Don't show warning since we're simulating SHAP in the API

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
            response = requests.get(f"{self.api_url}/health", timeout=30)  # 30 seconds
            return response.status_code == 200, response.json() if response.status_code == 200 else None
        except:
            return False, None
    
    def get_analytics(self):
        try:
            response = requests.get(f"{self.api_url}/analytics/summary", timeout=30)  # 30 seconds
            if response.status_code == 200:
                return response.json()
        except:
            pass
        return None
    
    def predict_single(self, customer_data):
        try:
            response = requests.post(f"{self.api_url}/predict", json=customer_data, timeout=60)  # 60 seconds
            if response.status_code == 200:
                return True, response.json()
            else:
                return False, f"API Error: {response.status_code}"
        except Exception as e:
            return False, f"Connection Error: {str(e)}"
    
    def predict_batch(self, customers_data):
        try:
            # For very large batches, split into chunks to avoid timeouts
            if len(customers_data) > 1000:
                # Process in chunks of 500 customers
                results = []
                total_customers = len(customers_data)
                
                for i in range(0, total_customers, 500):
                    chunk = customers_data[i:i+500]
                    chunk_response = requests.post(
                        f"{self.api_url}/batch_predict", 
                        json=chunk, 
                        timeout=300  # 5 minutes per chunk
                    )
                    
                    if chunk_response.status_code == 200:
                        chunk_result = chunk_response.json()
                        results.append(chunk_result)
                    else:
                        return False, f"API Error in chunk {i//500 + 1}: {chunk_response.status_code}"
                
                # Combine results from all chunks
                combined_result = {
                    "predictions": [],
                    "total_customers": 0,
                    "successful_predictions": 0,
                    "high_risk_count": 0,
                    "medium_risk_count": 0,
                    "low_risk_count": 0,
                    "churn_threshold": 0.45
                }
                
                for result in results:
                    combined_result["predictions"].extend(result["predictions"])
                    combined_result["total_customers"] += result["total_customers"]
                    combined_result["successful_predictions"] += result["successful_predictions"]
                    combined_result["high_risk_count"] += result["high_risk_count"]
                    combined_result["medium_risk_count"] += result["medium_risk_count"]
                    combined_result["low_risk_count"] += result["low_risk_count"]
                
                return True, combined_result
            else:
                # For smaller batches, process normally
                response = requests.post(f"{self.api_url}/batch_predict", json=customers_data, timeout=300)  # 5 minutes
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
        
    # --- THIS IS THE FIX ---
    # The 'if submitted:' block is now un-indented (moved out of 'with col2:')
    # This will make the results display *below* the columns, using the full page width.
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

# Helper function to generate human-readable reasons for churn predictions
def generate_human_readable_reason(feature, contribution, risk_level):
    """Generate human-readable explanations for feature contributions"""
    # High contribution (increases churn risk)
    if risk_level == "high":
        if feature == "tenure" and contribution > 0.1:
            return "Very short tenure - New customers are significantly more likely to churn"
        elif feature == "tenure" and contribution > 0.05:
            return "Short tenure - Recent customers have higher churn probability"
        elif feature == "MonthlyCharges" and contribution > 0.1:
            return "Very high monthly charges - Expensive services substantially increase churn risk"
        elif feature == "MonthlyCharges" and contribution > 0.05:
            return "High monthly charges - Cost is a key factor driving customers away"
        elif feature == "Contract" and contribution > 0.1:
            return "Month-to-month contract - Lack of commitment strongly correlates with churn"
        elif feature == "Contract" and contribution > 0.05:
            return "Short-term contract - Customers without long-term commitments are more likely to leave"
        elif feature == "InternetService" and "Fiber" in str(contribution) and contribution > 0.05:
            return "Fiber optic service - This service type has notably higher churn rates"
        elif feature == "PaymentMethod" and "check" in str(contribution) and contribution > 0.05:
            return "Electronic check payment - This payment method is associated with higher churn"
        elif feature == "OnlineSecurity" and contribution > 0.05:
            return "No online security - Lack of security features significantly increases churn risk"
        elif feature == "TechSupport" and contribution > 0.05:
            return "No tech support - Absence of support services drives customers away"
        elif feature == "SeniorCitizen" and contribution > 0.05:
            return "Senior citizen - This demographic shows elevated churn rates"
        elif feature == "PhoneService" and contribution > 0.05:
            return "Phone service issues - Problems with phone service notably increase churn risk"
        elif feature == "MultipleLines" and contribution > 0.05:
            return "Multiple lines without proper support - Complex services increase churn risk"
        elif feature == "StreamingTV" and contribution > 0.05:
            return "Streaming TV service without adequate support - Premium services increase expectations"
        else:
            # Generic message for other features with magnitude indicators
            magnitude = "significantly" if abs(contribution) > 0.1 else "moderately"
            return f"{magnitude} high {feature.replace('_', ' ').lower()} value - This factor increases churn risk"
    
    # Low contribution (decreases churn risk)
    elif risk_level == "low":
        if feature == "tenure" and contribution < -0.1:
            return "Very long tenure - Established customers are much less likely to churn"
        elif feature == "tenure" and contribution < -0.05:
            return "Long tenure - Customer loyalty significantly reduces churn probability"
        elif feature == "Contract" and "year" in str(contribution) and contribution < -0.1:
            return "Two-year contract - Long-term commitments strongly reduce churn rates"
        elif feature == "Contract" and "year" in str(contribution) and contribution < -0.05:
            return "Long-term contract - Extended commitments notably reduce churn risk"
        elif feature == "OnlineSecurity" and contribution < -0.05:
            return "Has online security - Security features help significantly retain customers"
        elif feature == "TechSupport" and contribution < -0.05:
            return "Has tech support - Support services substantially help retain customers"
        elif feature == "PaymentMethod" and "automatic" in str(contribution) and contribution < -0.05:
            return "Automatic payment method - Convenient payment significantly reduces churn risk"
        elif feature == "DeviceProtection" and contribution < -0.05:
            return "Has device protection - Additional services notably reduce churn risk"
        elif feature == "OnlineBackup" and contribution < -0.05:
            return "Has online backup - Value-added services help retain customers"
        elif feature == "StreamingMovies" and contribution < -0.05:
            return "Streaming movies with support - Bundled services reduce churn when well-supported"
        else:
            # Generic message for other features with magnitude indicators
            magnitude = "significantly" if abs(contribution) > 0.1 else "moderately"
            return f"{magnitude} beneficial {feature.replace('_', ' ').lower()} value - This factor reduces churn risk"
    
    return None

# Helper function to generate churn prevention recommendations
def generate_churn_prevention_recommendations(risk_factors, prediction_result):
    """Generate actionable recommendations to prevent customer churn"""
    recommendations = []
    
    # Get customer data from prediction result if available
    customer_id = prediction_result.get('customer_id', 'unknown')
    
    # Generate recommendations based on identified risk factors
    if 'tenure' in risk_factors:
        recommendations.append("🎁 **Offer a loyalty discount**: Provide a 10-15% discount for customers with short tenure to encourage longer commitment")
    
    if 'MonthlyCharges' in risk_factors:
        recommendations.append("💰 **Review pricing plan**: Suggest a more affordable plan or bundle services to provide better value")
    
    if 'Contract' in risk_factors:
        recommendations.append("📝 **Promote contract upgrades**: Offer incentives for upgrading from month-to-month to annual or bi-annual contracts")
    
    if 'InternetService' in risk_factors and any('Fiber' in str(f) for f in risk_factors):
        recommendations.append("🔧 **Enhance service quality**: Ensure consistent service quality for fiber optic customers and address any recurring issues")
    
    if 'PaymentMethod' in risk_factors and any('check' in str(f) for f in risk_factors):
        recommendations.append("💳 **Suggest automatic payment**: Recommend automatic payment methods with a small discount for convenience")
    
    if 'OnlineSecurity' in risk_factors:
        recommendations.append("🔒 **Provide free security upgrade**: Offer online security features at no additional cost for high-risk customers")
    
    if 'TechSupport' in risk_factors:
        recommendations.append("🎧 **Offer priority support**: Provide enhanced tech support or dedicated account manager for at-risk customers")
    
    if 'DeviceProtection' in risk_factors:
        recommendations.append("🛡️ **Include device protection**: Add device protection services to increase customer investment in the relationship")
    
    if 'StreamingTV' in risk_factors or 'StreamingMovies' in risk_factors:
        recommendations.append("📺 **Enhance entertainment package**: Improve streaming service quality or offer premium content at competitive rates")
    
    if 'SeniorCitizen' in risk_factors:
        recommendations.append("👵 **Senior-friendly services**: Provide specialized support and simplified plans tailored for senior customers")
    
    # General recommendations if no specific factors were identified
    if not recommendations:
        recommendations.append("⭐ **Proactive customer engagement**: Schedule regular check-ins to ensure customer satisfaction")
        recommendations.append("📞 **Customer satisfaction survey**: Conduct a detailed survey to identify potential issues")
    
    # Add general retention strategies
    recommendations.append("💌 **Personalized communication**: Send personalized offers and updates based on customer usage patterns")
    recommendations.append("📅 **Regular account review**: Schedule periodic reviews to ensure the customer's needs are being met")
    
    return recommendations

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
    
    # --- START: ADD SHAP PLOT ---
    
    # Display SHAP explanation regardless of whether SHAP is available locally
    # The API now provides simulated SHAP values when SHAP is not available
    if 'shap_explanation' in result and result['shap_explanation']:
        st.subheader("💡 Prediction Reasoning")
        
        try:
            shap_data = result['shap_explanation']
            base_value = shap_data['base_value']
            
            # Get feature names and values from the shap_data
            feature_names = list(shap_data['features'].keys())
            shap_values = np.array(list(shap_data['features'].values()))
            
            # Check if we have the required packages for visualization
            if SHAP_AVAILABLE and shap and st_shap:
                # Re-create the Explanation object for plotting
                # We don't have the original feature values here, but force_plot doesn't need them
                explanation = shap.Explanation(
                    values=shap_values,
                    base_values=base_value,
                    feature_names=feature_names
                )

                # Use st_shap to render the force plot
                # This plot shows which features pushed the prediction
                # from the "base value" (average) to the final probability.
                st_shap(shap.force_plot(base_value, shap_values, feature_names=feature_names))
            else:
                # Fallback: Display human-readable reasons instead of just feature contributions
                st.info("📝 Key factors influencing this prediction:")
                
                # Sort features by absolute contribution
                feature_contributions = list(zip(feature_names, shap_values))
                feature_contributions.sort(key=lambda x: abs(x[1]), reverse=True)
                
                # Generate human-readable reasons
                high_risk_factors = []
                low_risk_factors = []
                
                # Consider factors with significant impact (abs value > 0.03)
                significant_factors = [fc for fc in feature_contributions if abs(fc[1]) > 0.03]
                
                for feature, contribution in significant_factors[:5]:  # Top 5 most influential features
                    if contribution > 0.03:  # Positive contribution (increases churn risk)
                        reason = generate_human_readable_reason(feature, contribution, "high")
                        if reason:
                            high_risk_factors.append(reason)
                    elif contribution < -0.03:  # Negative contribution (decreases churn risk)
                        reason = generate_human_readable_reason(feature, contribution, "low")
                        if reason:
                            low_risk_factors.append(reason)
                
                # Display high risk factors (things that increase churn probability)
                if high_risk_factors:
                    st.markdown("**🔴 Factors increasing churn risk:**")
                    for i, factor in enumerate(high_risk_factors, 1):
                        st.markdown(f"{i}. {factor}")
                
                # Display low risk factors (things that decrease churn probability)
                if low_risk_factors:
                    st.markdown("**🟢 Factors reducing churn risk:**")
                    for i, factor in enumerate(low_risk_factors, 1):
                        st.markdown(f"{i}. {factor}")
                
                # If no strong factors, show a general message
                if not high_risk_factors and not low_risk_factors:
                    st.info("The prediction is based on several smaller factors rather than any dominant contributors.")
                elif len(high_risk_factors) + len(low_risk_factors) < 3:
                    st.info("The prediction is influenced by a combination of factors, with the above being the most significant.")
                
                # --- START: ADD RECOMMENDED ACTIONS ---
                
                # Generate recommended actions to prevent churn
                st.subheader("📋 Recommended Actions to Prevent Churn")
                
                # Collect risk factors for action recommendations
                risk_factors = [fc[0] for fc in significant_factors if fc[1] > 0.03]
                
                if risk_factors:
                    st.info("Based on the identified risk factors, here are recommended actions to retain this customer:")
                    
                    # Generate specific recommendations based on risk factors
                    recommendations = generate_churn_prevention_recommendations(risk_factors, result)
                    
                    for i, recommendation in enumerate(recommendations, 1):
                        st.markdown(f"{i}. {recommendation}")
                else:
                    st.success("✅ This customer has a low churn risk profile. Continue providing excellent service to maintain retention.")
                
                # --- END: ADD RECOMMENDED ACTIONS ---
                
                # Also show the detailed table for reference
                with st.expander("🔍 Detailed feature contributions"):
                    # Create a DataFrame for better visualization
                    shap_df = pd.DataFrame({
                        'Feature': feature_names,
                        'Contribution': shap_values
                    })
                    
                    # Sort by absolute contribution to show most important features first
                    shap_df['Abs_Contribution'] = abs(shap_df['Contribution'])
                    shap_df = shap_df.sort_values('Abs_Contribution', ascending=False).drop('Abs_Contribution', axis=1)
                    
                    # Color code the contributions
                    def color_contributions(val):
                        if val > 0:
                            return f"color: red; font-weight: bold"  # Increases churn risk
                        elif val < 0:
                            return f"color: green; font-weight: bold"  # Decreases churn risk
                        else:
                            return ""
                    
                    styled_df = shap_df.style.applymap(color_contributions, subset=['Contribution'])
                    st.dataframe(styled_df, use_container_width=True, hide_index=True)
                    
                    st.info("💡 Positive values increase churn probability, negative values decrease it.")
            
        except Exception as e:
            st.warning(f"Could not display SHAP plot: {e}")
            
    # --- END: ADD SHAP PLOT ---

def show_batch_prediction(predictor):
    st.header("📊 Batch Customer Prediction")
    
    uploaded_file = st.file_uploader("Choose CSV file", type=['csv'], help="Upload a CSV file with customer data")
    
    if uploaded_file is not None:
        try:
            # Reset file pointer to beginning
            uploaded_file.seek(0)
            
            # Try multiple approaches to read the CSV file
            df = None
            errors = []
            
            # Approach 1: Try with PyArrow (fastest for large files)
            if df is None:
                try:
                    df = pd.read_csv(uploaded_file, engine='pyarrow')
                    if df.empty:
                        df = None
                        errors.append("PyArrow engine: Empty DataFrame")
                    else:
                        st.success(f"✅ PyArrow engine successfully loaded {len(df)} customers")
                except Exception as e:
                    errors.append(f"PyArrow engine: {str(e)}")
                    uploaded_file.seek(0)  # Reset file pointer
            
            # Approach 2: Try with default C engine
            if df is None:
                try:
                    df = pd.read_csv(uploaded_file)
                    if df.empty:
                        df = None
                        errors.append("C engine: Empty DataFrame")
                    else:
                        st.success(f"✅ C engine successfully loaded {len(df)} customers")
                except Exception as e:
                    errors.append(f"C engine: {str(e)}")
                    uploaded_file.seek(0)  # Reset file pointer
            
            # Approach 3: Try with Python engine
            if df is None:
                try:
                    df = pd.read_csv(uploaded_file, engine='python')
                    if df.empty:
                        df = None
                        errors.append("Python engine: Empty DataFrame")
                    else:
                        st.success(f"✅ Python engine successfully loaded {len(df)} customers")
                except Exception as e:
                    errors.append(f"Python engine: {str(e)}")
            
            # If all approaches failed
            if df is None:
                st.error("Error reading file with all available methods:")
                for error in errors:
                    st.error(f"• {error}")
                st.info("💡 Tips for successful CSV upload:\n"
                       "1. Save your file as UTF-8 encoded CSV\n"
                       "2. Ensure it follows standard CSV format (comma-separated)\n"
                       "3. Check that column names match expected format\n"
                       "4. For very large files, consider using a sample first")
                return
            
            st.success(f"✅ Successfully loaded {len(df)} customers")
            
            st.subheader("Data Preview")
            st.dataframe(df.head(), use_container_width=True)
            
            if st.button("🚀 Predict All Customers", type="primary"):
                with st.spinner(f"Processing {len(df)} customers..."):
                    customers_data = df.to_dict('records')
                    
                    # Show progress for large batches
                    if len(customers_data) > 1000:
                        progress_bar = st.progress(0)
                        status_text = st.empty()
                        
                        # Process in chunks and update progress
                        chunk_size = 500
                        total_chunks = (len(customers_data) + chunk_size - 1) // chunk_size
                        results = []
                        
                        for i in range(0, len(customers_data), chunk_size):
                            chunk = customers_data[i:i+chunk_size]
                            chunk_num = i // chunk_size + 1
                            
                            status_text.text(f"Processing chunk {chunk_num} of {total_chunks}...")
                            progress_bar.progress(min(chunk_num / total_chunks, 1.0))
                            
                            success, result = predictor.predict_batch(chunk)
                            
                            if success:
                                results.append(result)
                            else:
                                st.error(f"Batch prediction failed for chunk {chunk_num}: {result}")
                                return
                            
                            # Small delay to allow UI updates
                            import time
                            time.sleep(0.1)
                        
                        # Combine results from all chunks
                        if results:
                            combined_result = {
                                "predictions": [],
                                "total_customers": 0,
                                "successful_predictions": 0,
                                "high_risk_count": 0,
                                "medium_risk_count": 0,
                                "low_risk_count": 0,
                                "churn_threshold": 0.45
                            }
                            
                            for result in results:
                                combined_result["predictions"].extend(result["predictions"])
                                combined_result["total_customers"] += result["total_customers"]
                                combined_result["successful_predictions"] += result["successful_predictions"]
                                combined_result["high_risk_count"] += result["high_risk_count"]
                                combined_result["medium_risk_count"] += result["medium_risk_count"]
                                combined_result["low_risk_count"] += result["low_risk_count"]
                            
                            display_batch_results(combined_result, df)
                            progress_bar.empty()
                            status_text.empty()
                    else:
                        # For smaller batches, process normally
                        success, result = predictor.predict_batch(customers_data)
                        
                        if success:
                            display_batch_results(result, df)
                        else:
                            st.error(f"Batch prediction failed: {result}")
                        
        except Exception as e:
            st.error(f"Unexpected error reading file: {str(e)}")
            st.info("💡 Try saving your file as UTF-8 encoded CSV or ensure it follows standard CSV format.")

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