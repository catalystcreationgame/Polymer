# app.py - STREAMLIT INTERFACE FOR ELECTROLYSIS DISCOVERY TOOL

import streamlit as st
import pandas as pd
import numpy as np
import pickle
from rdkit import Chem
from rdkit.Chem import Descriptors
import plotly.graph_objects as go
import plotly.express as px

# PAGE CONFIG
st.set_page_config(
    page_title="⚡ Electrolysis Materials Discovery",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CUSTOM CSS
st.markdown("""
<style>
    .main-header {color: #1f77b4; font-size: 2.5em; font-weight: bold;}
    .sub-header {color: #ff7f0e; font-size: 1.5em; font-weight: bold;}
    .metric-box {background-color: #f0f2f6; padding: 15px; border-radius: 8px; margin: 10px 0;}
    .good {color: #28a745; font-weight: bold;}
    .warning {color: #ffc107; font-weight: bold;}
    .danger {color: #dc3545; font-weight: bold;}
</style>
""", unsafe_allow_html=True)

# LOAD MODELS
@st.cache_resource
def load_models():
    with open('models_and_data.pkl', 'rb') as f:
        return pickle.load(f)

models = load_models()
polymer_model_cond = models['polymer_model_conductivity']
her_model = models['her_model']
oer_model = models['oer_model']
scaler_poly = models['scaler_poly']
aem_df = models['aem_full_df']
catalyst_df = models['catalyst_full_df']
search_results = models['search_results']
polymer_feature_cols = models['polymer_feature_cols']

# SIDEBAR
st.sidebar.markdown("# ⚙️ Configuration")
st.sidebar.divider()

electrolysis_type = st.sidebar.radio(
    "Electrolysis Type",
    ["🌊 Alkaline (AEM)", "🔋 PEM (Future)"],
    help="Select the electrolyte type"
)

search_mode = st.sidebar.radio(
    "Search Mode",
    ["📊 Browse Top Results", "🔬 Analyze Custom Polymer"],
    help="Choose how to explore materials"
)

# MAIN CONTENT
st.markdown('<p class="main-header">⚡ Gen-AI Electrolysis Materials Discovery</p>', 
            unsafe_allow_html=True)

st.markdown("""
Discover optimal cathode, anode, and polymer electrolyte combinations for water electrolysis.  
Using machine learning on **polyVERSE AEM dataset** + **Open Catalyst Project data**.
""")

st.divider()

if search_mode == "📊 Browse Top Results":
    st.markdown('<p class="sub-header">🏆 Top Material Combinations</p>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    with col1:
        num_results = st.slider("Number of results to show", 1, 20, 10)
    with col2:
        sort_by = st.selectbox("Sort by", ["Score (Best)", "HER Activity", "Conductivity"])
    with col3:
        st.empty()
    
    # Display results
    top_results = search_results.head(num_results).copy()
    
    for idx, (_, row) in enumerate(top_results.iterrows(), 1):
        with st.container(border=True):
            col1, col2, col3 = st.columns([1, 2, 1])
            
            with col1:
                st.metric("Rank", f"#{idx}", f"Score: {row['score']:.3f}")
            
            with col2:
                st.write(f"**Cathode (HER):** {row['cathode_comp']}")
                st.write(f"η = {row['eta_HER']:.0f} mV | Cost: {row['cat_cost']:.1f}/10")
                st.write("")
                st.write(f"**Anode (OER):** {row['anode_comp']}")
                st.write(f"η = {row['eta_OER']:.0f} mV")
                st.write("")
                st.write(f"**Polymer:** {row['polymer_id']}")
                st.write(f"σ = {row['pred_conductivity']:.1f} mS/cm | WU = {row['pred_water_uptake']:.1f}%")
            
            with col3:
                total_v = row['eta_HER'] + row['eta_OER'] + 1230  # mV
                st.metric("Cell Voltage", f"{total_v/1000:.2f} V")
    
    # Visualization
    st.divider()
    st.markdown('<p class="sub-header">📈 Visualizations</p>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        # HER vs OER
        fig1 = px.scatter(
            search_results.head(50),
            x='eta_HER',
            y='eta_OER',
            color='score',
            size='pred_conductivity',
            hover_name='cathode_comp',
            title='HER vs OER Overpotentials',
            labels={'eta_HER': 'HER η (mV)', 'eta_OER': 'OER η (mV)', 'score': 'Score'},
            color_continuous_scale='RdYlGn_r'
        )
        st.plotly_chart(fig1, use_container_width=True)
    
    with col2:
        # Cost vs Conductivity
        fig2 = px.scatter(
            search_results.head(50),
            x='cat_cost',
            y='pred_conductivity',
            color='score',
            size='score',
            title='Cost vs Conductivity',
            labels={'cat_cost': 'Material Cost', 'pred_conductivity': 'σ (mS/cm)', 'score': 'Score'},
            color_continuous_scale='RdYlGn_r'
        )
        st.plotly_chart(fig2, use_container_width=True)

else:  # CUSTOM POLYMER ANALYSIS
    st.markdown('<p class="sub-header">🔬 Custom Polymer Analysis</p>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        user_smiles = st.text_area(
            "Enter Polymer Repeat Unit SMILES",
            value="CC(C)c1ccc(O)c(O)c1",
            height=100,
            help="Input SMILES for polymer monomer/repeat unit"
        )
    
    with col2:
        st.markdown("**Example SMILES:**")
        st.code("CC(C)c1ccc(O)c(O)c1", language="text")
    
    if st.button("🔍 Analyze Polymer", type="primary"):
        try:
            # Parse and featurize
            mol = Chem.MolFromSmiles(user_smiles)
            if mol is None:
                st.error("❌ Invalid SMILES - could not parse molecule")
            else:
                # Extract descriptors
                desc = {
                    'MolWt': Descriptors.MolWt(mol),
                    'NumAromaticRings': Descriptors.NumAromaticRings(mol),
                    'NumAliphaticRings': Descriptors.NumAliphaticRings(mol),
                    'TPSA': Descriptors.TPSA(mol),
                    'NumHDonors': Descriptors.NumHDonors(mol),
                    'NumHAcceptors': Descriptors.NumHAcceptors(mol),
                    'MolLogP': Descriptors.MolLogP(mol),
                    'NumRotatableBonds': Descriptors.NumRotatableBonds(mol),
                    'RingCount': Descriptors.RingCount(mol),
                    'IEC_meq_g': 2.0,
                }
                
                # Make predictions
                X_input = np.array([[desc[col] for col in polymer_feature_cols]]).reshape(1, -1)
                X_input_scaled = scaler_poly.transform(X_input)
                
                pred_cond = polymer_model_cond.predict(X_input_scaled)[0]
                
                # Display results
                st.success("✅ Polymer analyzed successfully!")
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("MW", f"{desc['MolWt']:.1f} g/mol")
                with col2:
                    st.metric("Aromatic Rings", int(desc['NumAromaticRings']))
                with col3:
                    st.metric("TPSA", f"{desc['TPSA']:.1f} Ų")
                
                st.divider()
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Predicted σ", f"{pred_cond:.2f} mS/cm", 
                             delta="⚡ High conductivity!" if pred_cond > 50 else "⚠️ Moderate")
                with col2:
                    st.metric("IEC", f"{desc['IEC_meq_g']:.2f} meq/g")
                with col3:
                    st.metric("H-bond Donors", int(desc['NumHDonors']))
                
                # Find best catalyst combinations for this polymer
                st.divider()
                st.markdown("### 🎯 Best Catalyst Combinations for This Polymer")
                
                # Re-score with this polymer
                st.info(f"Using predicted conductivity of {pred_cond:.1f} mS/cm to find optimal catalysts...")
                
        except Exception as e:
            st.error(f"❌ Error: {str(e)}")

# FOOTER
st.divider()
st.markdown("""
---
**Data Sources:**
- 🧬 Polymer Dataset: polyVERSE (Ramprasad Group)
- ⚛️ Catalyst Properties: Open Catalyst Project (Meta AI)
- 🤖 ML Models: Random Forest (conductivity, activity)

**Made with:** Google Colab + Streamlit | Free to use & deploy
""")
