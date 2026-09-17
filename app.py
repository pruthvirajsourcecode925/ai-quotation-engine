import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(page_title="AI Quotation Engine", layout="centered")

# Load the trained model
@st.cache_resource
def load_model():
    try:
        return joblib.load('quote_predictor_model.pkl')
    except Exception as e:
        st.error(f"Error loading model: {e}. Did you run 'train_model.py' first?")
        return None

model_data = load_model()

# Custom CSS for better aesthetics
st.markdown("""
    <style>
    .big-font {
        font-size:20px !important;
        font-weight: bold;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        box-shadow: 2px 2px 5px rgba(0,0,0,0.1);
    }
    </style>
    """, unsafe_allow_html=True)

st.title("AI Price Optimization Engine")
st.markdown("""
Welcome to the internal pricing engine. Enter the details of a prospective software project, and the AI will predict the **Fair Market Value** based on our historical closing data. 

Compare your drafted quote against the AI's prediction to ensure we maximize profit margin without losing the client.
""")

st.markdown("---")
st.header("1. Enter Project Details")

col1, col2 = st.columns(2)

with col1:
    project_type = st.selectbox("Project Type", ['Web App', 'Mobile App', 'API Integration', 'Cloud Migration'])
    estimated_hours = st.number_input("Estimated Total Hours", min_value=10, max_value=5000, value=250, step=10)

with col2:
    client_size = st.selectbox("Client Size", ['Startup', 'SMB', 'Enterprise'])
    senior_devs = st.number_input("Senior Developers Required", min_value=0, max_value=20, value=1)
    junior_devs = st.number_input("Junior Developers Required", min_value=0, max_value=50, value=2)

st.markdown("---")
st.header("2. Your Draft Quote")
draft_quote = st.number_input("What is the price you plan to quote the client? ($)", min_value=0, value=20000, step=1000)

if st.button("Analyze Quote Valuation", use_container_width=True):
    if model_data:
        model = model_data['model']
        features = model_data['features']
        
        # Prepare input data
        input_df = pd.DataFrame({
            'Project_Type': [project_type],
            'Estimated_Hours': [estimated_hours],
            'Senior_Developer_Count': [senior_devs],
            'Junior_Developer_Count': [junior_devs],
            'Client_Size': [client_size]
        })
        
        # One hot encode and align features
        input_encoded = pd.get_dummies(input_df)
        # Ensure all columns from training are present
        for col in features:
            if col not in input_encoded.columns:
                input_encoded[col] = 0
        
        # Reorder columns to match training
        input_final = input_encoded[features]
        
        # Predict
        predicted_price = model.predict(input_final)[0]
        
        st.markdown("---")
        st.header("AI Valuation Analysis")
        
        st.markdown(f'<div class="metric-card"><h3>AI Predicted Fair Value</h3><h1 style="color:#0068c9;">${predicted_price:,.2f}</h1></div>', unsafe_allow_html=True)
        st.write("")
        
        # Business Logic
        variance = draft_quote - predicted_price
        variance_pct = (variance / predicted_price) * 100
        
        if variance_pct < -10:
            st.error(f"HIGH RISK: UNDERVALUED BY {abs(variance_pct):.1f}%")
            st.markdown(f"""
            Your quote of **${draft_quote:,.2f}** is significantly lower than the historical fair value. 
            **Recommendation:** You risk severe profit loss. Consider raising the price or reducing the scope.
            """)
        elif variance_pct > 15:
            st.warning(f"MODERATE RISK: OVERVALUED BY {variance_pct:.1f}%")
            st.markdown(f"""
            Your quote of **${draft_quote:,.2f}** is significantly higher than the historical fair value. 
            **Recommendation:** You risk losing this deal to a competitor unless you have strong justification for the premium pricing.
            """)
        else:
            st.success(f"OPTIMAL: FAIR VALUE (Variance: {variance_pct:.1f}%)")
            st.markdown(f"""
            Your quote of **${draft_quote:,.2f}** aligns well with historical pricing. 
            **Recommendation:** Safe to proceed with sending this quote to the client.
            """)
