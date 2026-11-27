import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="AI Quotation Engine", layout="wide", initial_sidebar_state="expanded", page_icon="🤖")

@st.cache_resource
def load_model():
    try:
        return joblib.load('quote_predictor_model.pkl')
    except Exception as e:
        st.error(f"Error loading model: {e}. Did you train the new model on Colab?")
        return None

model_data = load_model()

# Custom CSS for Premium Look
st.markdown("""
    <style>
    .main {background-color: #FAFAFA;}
    .metric-card {
        background-color: #FFFFFF;
        padding: 25px;
        border-radius: 12px;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0,0,0,0.05);
        border: 1px solid #EAEAEA;
    }
    .result-text { font-size: 1.2rem; color: #333; margin-top: 10px;}
    </style>
    """, unsafe_allow_html=True)

st.title("Enterprise AI Pricing Engine")
st.markdown("Predict the optimal fair market value for custom B2B software projects based on historical closing data.")
st.markdown("---")

col_input, col_result = st.columns([1.5, 1])

with col_input:
    st.subheader("1. Project Requirements")
    
    with st.expander("Core Scope", expanded=True):
        c1, c2 = st.columns(2)
        project_type = c1.selectbox("Project Type", ['Web App', 'Mobile App', 'API Integration', 'Cloud Migration'])
        estimated_hours = c2.number_input("Estimated Total Hours", min_value=10, max_value=5000, value=250, step=10)
        
        c3, c4 = st.columns(2)
        senior_devs = c3.number_input("Senior Developers Required", min_value=0, max_value=20, value=1)
        junior_devs = c4.number_input("Junior Developers Required", min_value=0, max_value=50, value=2)

    with st.expander("Business Context", expanded=True):
        c5, c6 = st.columns(2)
        client_size = c5.selectbox("Client Size", ['Startup', 'SMB', 'Enterprise'])
        client_region = c6.selectbox("Client Region", ['North America', 'Europe', 'Asia', 'Other'])
        
        c7, c8 = st.columns(2)
        client_relationship = c7.selectbox("Client Relationship", ['New Client', 'Repeat Client', 'Long-term Partner'])
        project_urgency = c8.selectbox("Project Urgency", ['Standard', 'Rush', 'Urgent'])
        
        post_launch = st.toggle("Include 1-Year Post-Launch Support & Maintenance", value=True)

with col_result:
    st.subheader("2. Quote Valuation")
    
    draft_quote = st.number_input("Proposed Quote Price ($)", min_value=0, value=25000, step=1000)
    
    st.markdown("<br>", unsafe_allow_html=True)
    analyze_btn = st.button("Run AI Valuation", use_container_width=True, type="primary")
    
    if analyze_btn and model_data:
        model = model_data['model']
        features = model_data['features']
        
        # Prepare input data
        input_df = pd.DataFrame({
            'Project_Type': [project_type],
            'Estimated_Hours': [estimated_hours],
            'Senior_Developer_Count': [senior_devs],
            'Junior_Developer_Count': [junior_devs],
            'Client_Size': [client_size],
            'Project_Urgency': [project_urgency],
            'Client_Relationship': [client_relationship],
            'Client_Region': [client_region],
            'Post_Launch_Support': [post_launch]
        })
        
        # One hot encode and align features
        categorical_cols = ['Project_Type', 'Client_Size', 'Project_Urgency', 'Client_Relationship', 'Client_Region']
        input_encoded = pd.get_dummies(input_df, columns=categorical_cols)
        input_encoded['Post_Launch_Support'] = input_encoded['Post_Launch_Support'].astype(int)
        
        # Ensure all columns from training are present
        for col in features:
            if col not in input_encoded.columns:
                input_encoded[col] = 0
                
        input_final = input_encoded[features]
        
        # Predict
        predicted_price = model.predict(input_final)[0]
        
        st.markdown("---")
        st.markdown(f'<div class="metric-card"><h3 style="color: #666;">AI Fair Value</h3><h1 style="color:#0068c9; font-size: 3rem;">${predicted_price:,.2f}</h1></div>', unsafe_allow_html=True)
        
        variance = draft_quote - predicted_price
        variance_pct = (variance / predicted_price) * 100
        
        st.markdown("<br>", unsafe_allow_html=True)
        if variance_pct < -10:
            st.error(f"HIGH RISK: UNDERVALUED BY {abs(variance_pct):.1f}%")
            st.markdown(f"<div class='result-text'>Your quote is significantly lower than market value. You are risking profit margin. Consider raising to at least ${predicted_price * 0.9:,.0f}.</div>", unsafe_allow_html=True)
        elif variance_pct > 15:
            st.warning(f"MODERATE RISK: OVERVALUED BY {variance_pct:.1f}%")
            st.markdown(f"<div class='result-text'>Your quote is significantly higher than historical wins. You risk losing this deal unless justified.</div>", unsafe_allow_html=True)
        else:
            st.success(f"OPTIMAL PRICING (Variance: {variance_pct:.1f}%)")
            st.markdown(f"<div class='result-text'>Your quote aligns perfectly with historical fair value. Safe to send!</div>", unsafe_allow_html=True)
