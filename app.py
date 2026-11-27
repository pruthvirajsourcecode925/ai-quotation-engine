import streamlit as st
import pandas as pd
import joblib
import os

# ── Gemini 4 Hydrogen ────────────────────────────────────────────
try:
    from google import genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False

st.set_page_config(
    page_title="AI Quotation Engine",
    layout="wide",
    initial_sidebar_state="expanded",
    page_icon="🤖"
)

# ── Custom CSS ───────────────────────────────────────────────────
st.markdown("""
    <style>
    .main {background-color: #F0F4FF;}
    .metric-card {
        background: linear-gradient(135deg, #0D1B3E 0%, #1F4E99 100%);
        padding: 28px;
        border-radius: 16px;
        text-align: center;
        box-shadow: 0 8px 24px rgba(31,110,255,0.25);
    }
    .metric-label { font-size: 0.95rem; color: #A8C4FF; font-weight: 600; letter-spacing: 1px; text-transform: uppercase; }
    .metric-value { font-size: 2.8rem; font-weight: 800; color: #FFC107; margin: 6px 0; }
    .gemini-box {
        background: linear-gradient(135deg, #0A1628 0%, #1A1A2E 100%);
        border: 1px solid #1F78FF;
        border-radius: 14px;
        padding: 20px 22px;
        margin-top: 16px;
    }
    .gemini-title {
        color: #A8C4FF;
        font-size: 0.85rem;
        font-weight: 700;
        letter-spacing: 1.2px;
        text-transform: uppercase;
        margin-bottom: 10px;
    }
    .gemini-text { color: #E8F0FF; font-size: 0.95rem; line-height: 1.7; }
    .stButton > button {
        border-radius: 10px;
        font-weight: 600;
        font-size: 1rem;
    }
    </style>
""", unsafe_allow_html=True)

# ── Load XGBoost Model ───────────────────────────────────────────
@st.cache_resource
def load_model():
    try:
        return joblib.load('quote_predictor_model.pkl')
    except Exception as e:
        st.error(f"Model load error: {e}. Please ensure quote_predictor_model.pkl exists.")
        return None

# ── Gemini Client ────────────────────────────────────────────────
@st.cache_resource
def get_gemini_client():
    if not GEMINI_AVAILABLE:
        return None
    api_key = st.secrets.get("GEMINI_API_KEY", os.environ.get("GEMINI_API_KEY", ""))
    if not api_key:
        return None
    return genai.Client(api_key=api_key)

# ── Gemini Explanation Function ──────────────────────────────────
def get_gemini_explanation(client, deal_details: dict, predicted_price: float,
                            draft_quote: float, variance_pct: float) -> str:
    """Call Gemini 4 Hydrogen to explain the AI prediction in business language."""

    risk_label = (
        "HIGH RISK — Undervalued (losing profit)"   if variance_pct < -10 else
        "MODERATE RISK — Overvalued (may lose deal)" if variance_pct > 15  else
        "OPTIMAL — Safe to send"
    )

    prompt = f"""
You are an expert B2B pricing advisor integrated into an AI Quotation Engine.
A salesperson just received an AI-predicted quote price. Your job is to:
1. Briefly explain WHY the AI suggested this price (3-4 bullet points based on deal factors)
2. Give ONE clear recommendation about their proposed quote
3. Keep your answer concise, professional, and easy to understand

Deal Details:
- Project Type: {deal_details['project_type']}
- Estimated Hours: {deal_details['hours']} hours
- Senior Developers: {deal_details['senior_devs']}
- Junior Developers: {deal_details['junior_devs']}
- Client Size: {deal_details['client_size']}
- Client Region: {deal_details['client_region']}
- Client Relationship: {deal_details['relationship']}
- Project Urgency: {deal_details['urgency']}
- Post-Launch Support Included: {deal_details['support']}

AI Predicted Fair Price: ${predicted_price:,.2f}
Salesperson's Proposed Quote: ${draft_quote:,.2f}
Variance: {variance_pct:+.1f}%
Risk Assessment: {risk_label}

Respond in this exact format:
**Why this price was predicted:**
• [reason 1]
• [reason 2]
• [reason 3]

**Recommendation:**
[One clear sentence advising the salesperson what to do]
"""
    interaction = client.interactions.create(
        model="gemini-4-hydrogen",
        input=prompt,
        store=False
    )
    return interaction.output_text or "Unable to generate explanation."


def get_gemini_chat_reply(client, user_message: str, deal_context: str,
                           prev_id: str = None) -> tuple[str, str]:
    """Multi-turn chat with Gemini 4 Hydrogen about the quote."""
    system = (
        "You are a smart pricing assistant inside an AI Quotation Engine app. "
        "Answer questions concisely and helpfully. Only discuss topics related to "
        "the current deal, pricing strategy, or the AI model's prediction. "
        f"Current deal context: {deal_context}"
    )
    kwargs = dict(
        model="gemini-4-hydrogen",
        input=user_message,
        system_instruction=system,
        store=True,
    )
    if prev_id:
        kwargs["previous_interaction_id"] = prev_id

    interaction = client.interactions.create(**kwargs)
    return interaction.output_text or "...", interaction.id


# ═══════════════════════════════════════════════════════════════════
# APP UI
# ═══════════════════════════════════════════════════════════════════
model_data  = load_model()
gemini_client = get_gemini_client()

# Header
st.markdown("""
<div style='text-align:center; padding: 10px 0 4px 0;'>
    <h1 style='color:#0D1B3E; font-size:2.4rem; font-weight:800; margin-bottom:0;'>
        🤖 AI Quotation Engine
    </h1>
    <p style='color:#5A6A85; font-size:1.05rem; margin-top:4px;'>
        XGBoost Pricing Intelligence &nbsp;+&nbsp;
        <span style='color:#1F78FF; font-weight:700;'>✦ Gemini 4 Hydrogen</span> Advisor
    </p>
</div>
""", unsafe_allow_html=True)
st.markdown("---")

col_input, col_result = st.columns([1.5, 1], gap="large")

# ── LEFT: Inputs ─────────────────────────────────────────────────
with col_input:
    st.subheader("📋 Project Requirements")

    with st.expander("Core Scope", expanded=True):
        c1, c2 = st.columns(2)
        project_type    = c1.selectbox("Project Type",
                            ['Web App', 'Mobile App', 'API Integration', 'Cloud Migration'])
        estimated_hours = c2.number_input("Estimated Total Hours",
                            min_value=10, max_value=5000, value=250, step=10)
        c3, c4 = st.columns(2)
        senior_devs = c3.number_input("Senior Developers", min_value=0, max_value=20, value=1)
        junior_devs = c4.number_input("Junior Developers", min_value=0, max_value=50, value=2)

    with st.expander("Business Context", expanded=True):
        c5, c6 = st.columns(2)
        client_size     = c5.selectbox("Client Size",    ['Startup', 'SMB', 'Enterprise'])
        client_region   = c6.selectbox("Client Region",  ['North America', 'Europe', 'Asia', 'Other'])
        c7, c8 = st.columns(2)
        client_rel      = c7.selectbox("Client Relationship",
                            ['New Client', 'Repeat Client', 'Long-term Partner'])
        urgency         = c8.selectbox("Project Urgency", ['Standard', 'Rush', 'Urgent'])
        post_launch     = st.toggle("Include 1-Year Post-Launch Support & Maintenance", value=True)

# ── RIGHT: Results ────────────────────────────────────────────────
with col_result:
    st.subheader("💰 Quote Valuation")
    draft_quote  = st.number_input("Your Proposed Quote ($)",
                    min_value=0, value=25000, step=1000)
    st.markdown("<br>", unsafe_allow_html=True)
    analyze_btn  = st.button("🚀 Run AI Valuation", use_container_width=True, type="primary")

    if analyze_btn and model_data:
        model    = model_data['model']
        features = model_data['features']

        # Build input dataframe
        input_df = pd.DataFrame({
            'Project_Type':            [project_type],
            'Estimated_Hours':         [estimated_hours],
            'Senior_Developer_Count':  [senior_devs],
            'Junior_Developer_Count':  [junior_devs],
            'Client_Size':             [client_size],
            'Project_Urgency':         [urgency],
            'Client_Relationship':     [client_rel],
            'Client_Region':           [client_region],
            'Post_Launch_Support':     [post_launch],
        })

        categorical_cols = ['Project_Type', 'Client_Size', 'Project_Urgency',
                            'Client_Relationship', 'Client_Region']
        input_encoded = pd.get_dummies(input_df, columns=categorical_cols)
        input_encoded['Post_Launch_Support'] = input_encoded['Post_Launch_Support'].astype(int)
        for col in features:
            if col not in input_encoded.columns:
                input_encoded[col] = 0
        input_final = input_encoded[features]

        # XGBoost Prediction
        predicted_price = model.predict(input_final)[0]
        variance        = draft_quote - predicted_price
        variance_pct    = (variance / predicted_price) * 100

        # Save to session state so chat tab can use it
        st.session_state['predicted_price'] = predicted_price
        st.session_state['draft_quote']     = draft_quote
        st.session_state['variance_pct']    = variance_pct
        st.session_state['deal'] = dict(
            project_type=project_type, hours=estimated_hours,
            senior_devs=senior_devs,  junior_devs=junior_devs,
            client_size=client_size,  client_region=client_region,
            relationship=client_rel,  urgency=urgency,
            support=post_launch
        )
        st.session_state['chat_history'] = []
        st.session_state['last_interaction_id'] = None

        # ── Price Card ──────────────────────────────────────────
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">AI Fair Market Value</div>
            <div class="metric-value">${predicted_price:,.0f}</div>
            <div style="color:#A8C4FF; font-size:0.85rem;">Powered by XGBoost</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # ── Risk Badge ──────────────────────────────────────────
        if variance_pct < -10:
            st.error(f"🔴 HIGH RISK: Undervalued by {abs(variance_pct):.1f}%")
        elif variance_pct > 15:
            st.warning(f"🟡 CAUTION: Overvalued by {variance_pct:.1f}%")
        else:
            st.success(f"🟢 OPTIMAL PRICING  (Variance: {variance_pct:+.1f}%)")

        # ── Gemini 4 Hydrogen Explanation ───────────────────────
        if gemini_client:
            with st.spinner("✦ Gemini 4 Hydrogen is analyzing your deal..."):
                explanation = get_gemini_explanation(
                    gemini_client,
                    st.session_state['deal'],
                    predicted_price, draft_quote, variance_pct
                )
                st.session_state['explanation'] = explanation

            st.markdown(f"""
            <div class="gemini-box">
                <div class="gemini-title">✦ Gemini 4 Hydrogen — Deal Advisor</div>
                <div class="gemini-text">{explanation.replace(chr(10), '<br>')}</div>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.info("💡 Add GEMINI_API_KEY to Streamlit secrets to enable the Gemini Advisor.")

# ══════════════════════════════════════════════════════════════════
# GEMINI CHAT TAB (shows only after a prediction is made)
# ══════════════════════════════════════════════════════════════════
if 'predicted_price' in st.session_state and gemini_client:
    st.markdown("---")
    st.markdown("""
    <h3 style='color:#0D1B3E;'>
        ✦ Ask Gemini 4 Hydrogen About This Deal
    </h3>
    <p style='color:#5A6A85; font-size:0.92rem;'>
        Ask anything about this quote — pricing strategy, risk, negotiation tips, etc.
    </p>
    """, unsafe_allow_html=True)

    # Display chat history
    for msg in st.session_state.get('chat_history', []):
        with st.chat_message(msg['role'],
                             avatar="🧑‍💼" if msg['role'] == "user" else "✦"):
            st.markdown(msg['content'])

    # Chat input
    user_q = st.chat_input("Ask anything about this quote...")

    if user_q:
        # Show user message
        st.session_state['chat_history'].append({"role": "user", "content": user_q})
        with st.chat_message("user", avatar="🧑‍💼"):
            st.markdown(user_q)

        # Build deal context string
        d = st.session_state['deal']
        context = (
            f"Project: {d['project_type']}, {d['hours']}h, "
            f"{d['senior_devs']} senior + {d['junior_devs']} junior devs, "
            f"Client: {d['client_size']} / {d['client_region']} / {d['relationship']}, "
            f"Urgency: {d['urgency']}, Support: {d['support']}. "
            f"AI Price: ${st.session_state['predicted_price']:,.0f}, "
            f"User Quote: ${st.session_state['draft_quote']:,.0f}, "
            f"Variance: {st.session_state['variance_pct']:+.1f}%."
        )

        with st.chat_message("assistant", avatar="✦"):
            with st.spinner("Gemini is thinking..."):
                reply, new_id = get_gemini_chat_reply(
                    gemini_client, user_q, context,
                    prev_id=st.session_state.get('last_interaction_id')
                )
                st.session_state['last_interaction_id'] = new_id
                st.markdown(reply)
                st.session_state['chat_history'].append(
                    {"role": "assistant", "content": reply}
                )

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align:center; color:#9BA8BB; font-size:0.82rem; padding:4px 0 12px 0;'>
    AI Quotation Engine &nbsp;|&nbsp; XGBoost + ✦ Gemini 4 Hydrogen &nbsp;|&nbsp;
    MCA Project &nbsp;|&nbsp; Guide: Dr. Binod Kumar
</div>
""", unsafe_allow_html=True)
