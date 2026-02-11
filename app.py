import streamlit as st
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
import cv2
import pickle
import io
import base64

# Page config (MUST be first Streamlit command)
st.set_page_config(
    page_title="BaTu.ai - Brain Tumor Detection",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Function to convert image to base64
def get_base64_image(image_path):
    """Convert image to base64 for embedding in HTML"""
    try:
        with open(image_path, "rb") as img_file:
            return base64.b64encode(img_file.read()).decode()
    except:
        return None

# Try to load brain image
brain_img_base64 = get_base64_image("assets/brain_icon.jpg")

# CSS - DOMINAN HIJAU + ARIAL FONT
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Arial&display=swap');
    
    * { 
        font-family: Arial, sans-serif !important;
    }
    
    :root {
        --primary-green: #2D5F3F;
        --primary-green-light: #3A7F52;
        --primary-green-dark: #1B3A28;
        --accent-green: #4CAF50;
        --accent-red: #DC2626;
        --bg-green-light: #E8F5E9;
        --bg-white: #FFFFFF;
        --text-dark: #1B3A28;
        --text-gray: #5F7D6A;
        --border-green: #81C784;
    }
    
    .main { 
        background: linear-gradient(135deg, #F1F8F4 0%, #E8F5E9 100%);
    }
    
    /* Header Section - GREEN DOMINANT */
    .header-container {
        background: linear-gradient(135deg, var(--primary-green) 0%, var(--primary-green-dark) 100%);
        padding: 40px 0;
        margin: -80px -100px 50px -100px;
        text-align: center;
        border-bottom: 6px solid var(--accent-green);
        box-shadow: 0 6px 25px rgba(45, 95, 63, 0.4);
    }
    
    .brand-container {
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 25px;
    }
    
    .brain-icon {
        width: 120px;
        height: 120px;
        border-radius: 50%;
        border: 4px solid var(--accent-green);
        box-shadow: 0 4px 15px rgba(76, 175, 80, 0.5);
        animation: float 3s ease-in-out infinite;
    }
    
    @keyframes float {
        0%, 100% { transform: translateY(0px); }
        50% { transform: translateY(-10px); }
    }
    
    .brand-name {
        font-size: 4.5rem;
        font-weight: 900;
        color: white;
        letter-spacing: 2px;
        text-shadow: 3px 3px 6px rgba(0,0,0,0.3);
        font-family: Arial, sans-serif !important;
    }
    
    .brand-name .ba { color: white; }
    .brand-name .tu { color: var(--accent-green); }
    .brand-name .ai { 
        color: #FFD700; 
        font-size: 0.7em; 
        vertical-align: super;
    }
    
    .tagline {
        font-size: 1.3rem;
        color: #B8E6D5;
        margin-top: 15px;
        font-weight: 600;
        font-family: Arial, sans-serif !important;
    }
    
    /* Section Headers - GREEN */
    .section-header {
        font-size: 1.7rem;
        font-weight: 800;
        color: var(--primary-green);
        margin: 35px 0 25px 0;
        padding-bottom: 15px;
        border-bottom: 4px solid var(--accent-green);
        display: inline-block;
        font-family: Arial, sans-serif !important;
    }
    
    /* Info Cards - GREEN ACCENT */
    .info-card {
        background: white;
        border: 2px solid var(--border-green);
        border-left: 6px solid var(--primary-green);
        border-radius: 15px;
        padding: 25px;
        margin: 20px 0;
        box-shadow: 0 4px 12px rgba(45, 95, 63, 0.15);
        transition: all 0.3s ease;
    }
    
    .info-card:hover {
        box-shadow: 0 6px 20px rgba(76, 175, 80, 0.3);
        transform: translateY(-3px);
        border-color: var(--accent-green);
    }
    
    /* Prediction Box - GREEN & RED */
    .prediction-result {
        background: linear-gradient(135deg, var(--primary-green) 0%, var(--primary-green-light) 100%);
        padding: 45px;
        border-radius: 18px;
        margin: 30px 0;
        box-shadow: 0 10px 30px rgba(45, 95, 63, 0.4);
        color: white;
        text-align: center;
        border: 3px solid var(--accent-green);
    }
    
    .prediction-result.tumor-detected {
        background: linear-gradient(135deg, var(--accent-red) 0%, #B91C1C 100%);
        border-color: #FF6B6B;
    }
    
    .prediction-class {
        font-size: 3.5rem;
        font-weight: 900;
        margin: 20px 0;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
        font-family: Arial, sans-serif !important;
    }
    
    /* XAI Box - YELLOW-GREEN */
    .xai-box {
        background: linear-gradient(135deg, #FFF9C4 0%, #F0F4C3 100%);
        border-left: 6px solid #9CCC65;
        border-radius: 15px;
        padding: 28px;
        margin: 25px 0;
        box-shadow: 0 5px 15px rgba(156, 204, 101, 0.3);
    }
    
    .xai-content {
        font-size: 1.08rem;
        color: #33691E;
        line-height: 1.9;
        font-weight: 500;
        font-family: Arial, sans-serif !important;
    }
    
    /* Buttons - GREEN */
    .stButton>button {
        background: linear-gradient(135deg, var(--primary-green) 0%, var(--accent-green) 100%);
        color: white;
        font-weight: 800;
        border: none;
        padding: 18px 45px;
        border-radius: 12px;
        font-size: 1.1rem;
        text-transform: uppercase;
        box-shadow: 0 5px 15px rgba(76, 175, 80, 0.4);
        transition: all 0.3s ease;
        font-family: Arial, sans-serif !important;
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(76, 175, 80, 0.5);
        background: linear-gradient(135deg, var(--accent-green) 0%, var(--primary-green) 100%);
    }
    
    /* Sidebar - GREEN THEME */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #E8F5E9 0%, white 100%);
        border-right: 3px solid var(--accent-green);
    }
    
    [data-testid="stSidebar"] h1, 
    [data-testid="stSidebar"] h2, 
    [data-testid="stSidebar"] h3 {
        color: var(--primary-green);
        font-weight: 800;
        font-family: Arial, sans-serif !important;
    }
    
    /* Tabs - GREEN */
    .stTabs [data-baseweb="tab-list"] {
        gap: 15px;
        background-color: white;
        border-bottom: 3px solid var(--border-green);
    }
    
    .stTabs [data-baseweb="tab"] {
        background-color: transparent;
        color: var(--text-gray);
        font-weight: 700;
        padding: 15px 30px;
        border-bottom: 4px solid transparent;
        font-family: Arial, sans-serif !important;
    }
    
    .stTabs [data-baseweb="tab"]:hover {
        background-color: var(--bg-green-light);
        color: var(--primary-green);
    }
    
    .stTabs [aria-selected="true"] {
        color: var(--primary-green);
        border-bottom: 4px solid var(--accent-green);
        background-color: var(--bg-green-light);
    }
    
    /* File Uploader - GREEN */
    .uploadedFile {
        background-color: white;
        border: 3px dashed var(--accent-green) !important;
        border-radius: 12px;
    }
    
    /* Success/Info Messages - GREEN */
    .stSuccess {
        background-color: #C8E6C9;
        border-left: 5px solid var(--accent-green);
        color: var(--primary-green-dark);
        font-family: Arial, sans-serif !important;
    }
    
    .stInfo {
        background-color: #E8F5E9;
        border-left: 5px solid var(--primary-green);
        color: var(--text-dark);
        font-family: Arial, sans-serif !important;
    }
    
    /* Footer - GREEN */
    .footer {
        text-align: center;
        padding: 40px;
        background: linear-gradient(135deg, var(--primary-green) 0%, var(--primary-green-dark) 100%);
        margin: 60px -100px -80px -100px;
        color: white;
        border-top: 6px solid var(--accent-green);
        font-family: Arial, sans-serif !important;
    }
    
    .footer-brand {
        font-size: 2rem;
        font-weight: 900;
        margin-bottom: 15px;
        font-family: Arial, sans-serif !important;
    }
    
    /* Responsive */
    @media (max-width: 768px) {
        .header-container {
            padding: 30px 0;
            margin: -60px -20px 30px -20px;
        }
        
        .brand-name {
            font-size: 3rem;
        }
        
        .brain-icon {
            width: 80px;
            height: 80px;
        }
        
        .footer {
            margin: 40px -20px -60px -20px;
        }
    }
</style>
""", unsafe_allow_html=True)

# Header with Brain Image
if brain_img_base64:
    st.markdown(f"""
    <div class="header-container">
        <div class="brand-container">
            <img src="data:image/jpeg;base64,{brain_img_base64}" class="brain-icon" alt="Brain"/>
            <h1 class="brand-name">
                <span class="ba">Ba</span><span class="tu">Tu</span><span class="ai">.ai</span>
            </h1>
        </div>
        <p class="tagline">Brain Tumor Detection with AI Technology</p>
    </div>
    """, unsafe_allow_html=True)
else:
    # Fallback tanpa gambar
    st.markdown("""
    <div class="header-container">
        <div class="brand-container">
            <div style="font-size: 5rem;">🧠</div>
            <h1 class="brand-name">
                <span class="ba">Ba</span><span class="tu">Tu</span><span class="ai">.ai</span>
            </h1>
        </div>
        <p class="tagline">Brain Tumor Detection with AI Technology</p>
    </div>
    """, unsafe_allow_html=True)

# ==========================================
# LAZY LOADING
# ==========================================

@st.cache_resource
def load_tensorflow():
    """Lazy load TensorFlow"""
    import tensorflow as tf
    return tf

@st.cache_resource
def load_model_and_classes():
    """Load model and class names"""
    tf = load_tensorflow()
    
    try:
        model = tf.keras.models.load_model("models/best_model_phase2.h5")
        with open("models/class_names.pkl", "rb") as f:
            class_names = pickle.load(f)
        return model, class_names
    except FileNotFoundError:
        st.error("❌ Model files not found!")
        st.error("Please ensure these files exist:")
        st.code("models/best_model_phase2.h5\nmodels/class_names.pkl")
        st.stop()
    except Exception as e:
        st.error(f"❌ Error loading model: {e}")
        st.stop()

# Load resources
with st.spinner("🔄 Loading AI models..."):
    tf = load_tensorflow()
    model, class_names = load_model_and_classes()

from utils.preprocessing import preprocess_image
from utils.gradcam import make_gradcam_heatmap, create_gradcam_overlay

st.success("✅ AI models loaded successfully!")

# ==========================================
# FUNCTIONS
# ==========================================

def predict_with_confidence(model, img_array, class_names):
    """Make prediction"""
    predictions = model.predict(img_array, verbose=0)
    pred_probs = predictions[0]
    
    pred_class_idx = np.argmax(pred_probs)
    pred_class = class_names[pred_class_idx]
    pred_confidence = float(pred_probs[pred_class_idx])
    
    top_indices = np.argsort(pred_probs)[::-1][:3]
    top_predictions = [(class_names[i], float(pred_probs[i])) for i in top_indices]
    
    return {
        'class': pred_class,
        'confidence': pred_confidence,
        'class_idx': pred_class_idx,
        'all_probs': pred_probs,
        'top_predictions': top_predictions
    }

def generate_xai_explanation(pred_class, confidence):
    """Generate explanation"""
    explanations = {
        'glioma': {
            'title': '🔴 Glioma Tumor Detected',
            'description': f"""
            The AI model identified patterns consistent with **Glioma**, a tumor from glial cells.
            
            **Key Indicators:**
            - Irregular tumor boundaries with infiltrative growth
            - Variable signal intensity suggesting heterogeneous tissue
            - Confidence: **{confidence*100:.2f}%**
            
            ⚠️ **Recommendation:** Urgent neurological consultation required.
            """,
            'is_tumor': True
        },
        'meningioma': {
            'title': '🟠 Meningioma Tumor Detected',
            'description': f"""
            Analysis indicates **Meningioma**, a tumor from brain protective membranes.
            
            **Key Indicators:**
            - Well-circumscribed, round/oval mass
            - Extra-axial location
            - Confidence: **{confidence*100:.2f}%**
            
            ⚠️ **Recommendation:** Neurosurgical evaluation needed.
            """,
            'is_tumor': True
        },
        'pituitary': {
            'title': '🟣 Pituitary Tumor Detected',
            'description': f"""
            Model detected **Pituitary Tumor** in pituitary gland.
            
            **Key Indicators:**
            - Mass in sella turcica
            - Possible suprasellar extension
            - Confidence: **{confidence*100:.2f}%**
            
            ⚠️ **Recommendation:** Endocrinology consultation required.
            """,
            'is_tumor': True
        },
        'notumor': {
            'title': '✅ No Tumor Detected',
            'description': f"""
            AI analysis indicates **No Tumor** - normal brain structures.
            
            **Key Indicators:**
            - Normal brain tissue
            - No mass effect
            - Confidence: **{confidence*100:.2f}%**
            
            ✅ **Interpretation:** Normal MRI scan.
            """,
            'is_tumor': False
        }
    }
    return explanations.get(pred_class, explanations['notumor'])

# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:
    st.markdown("### 🔧 Model Configuration")
    st.markdown("---")
    
    st.markdown("#### 📊 Model Info")
    st.info(f"""
    **Architecture:** EfficientNetB0  
    **Input Size:** 224×224  
    **Classes:** {len(class_names)}  
    **Validation Acc:** 91.5%
    """)
    
    st.markdown("#### 🎨 Visualization")
    gradcam_alpha = st.slider("Heatmap Opacity", 0.2, 0.8, 0.4, 0.1)
    
    st.markdown("---")
    st.markdown("#### ℹ️ Classes")
    for cls in class_names:
        emoji = {'glioma': '🔴', 'meningioma': '🟠', 'pituitary': '🟣', 'notumor': '✅'}
        st.markdown(f"**{emoji.get(cls, '•')} {cls.title().replace('Notumor', 'No Tumor')}**")

# ==========================================
# MAIN CONTENT
# ==========================================

st.markdown('<p class="section-header">📤 Upload Brain MRI Scan</p>', unsafe_allow_html=True)

uploaded_file = st.file_uploader("Choose MRI Image (PNG, JPG, JPEG)", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    
    col1, col2 = st.columns(2, gap="large")
    
    with col1:
        st.markdown("#### 🖼️ Original MRI")
        st.image(image, use_container_width=True)
    
    with col2:
        st.markdown("#### 🔬 Preprocessed")
        img_preprocessed, img_resized = preprocess_image(image)
        st.image(img_resized, use_container_width=True)
    
    st.markdown("---")
    
    if st.button("🚀 ANALYZE MRI SCAN", type="primary", use_container_width=True):
        with st.spinner("🔄 Analyzing..."):
            result = predict_with_confidence(model, img_preprocessed, class_names)
            
            heatmap = make_gradcam_heatmap(
                img_preprocessed, model, 
                layer_name="top_conv",
                pred_index=result['class_idx']
            )
            
            overlay_img, heatmap_color = create_gradcam_overlay(
                img_resized, heatmap, alpha=gradcam_alpha
            )
        
        st.session_state['result'] = result
        st.session_state['overlay_img'] = overlay_img
        st.session_state['heatmap_color'] = heatmap_color
        st.session_state['img_resized'] = img_resized
        
        st.success("✅ Analysis Complete!")
        st.rerun()

# Display results
if 'result' in st.session_state:
    result = st.session_state['result']
    overlay_img = st.session_state['overlay_img']
    heatmap_color = st.session_state['heatmap_color']
    img_resized = st.session_state['img_resized']
    
    st.markdown("---")
    
    is_tumor = result['class'] != 'notumor'
    box_class = "tumor-detected" if is_tumor else ""
    
    st.markdown(f"""
    <div class="prediction-result {box_class}">
        <p style="font-size: 1.3rem; opacity: 0.95; font-weight: 700;">🎯 DIAGNOSIS</p>
        <p class="prediction-class">{result['class'].upper().replace('NOTUMOR', 'NO TUMOR')}</p>
        <p style="font-size: 1.7rem; font-weight: 800;">Confidence: {result['confidence']*100:.2f}%</p>
    </div>
    """, unsafe_allow_html=True)
    
    xai = generate_xai_explanation(result['class'], result['confidence'])
    
    st.markdown(f"""
    <div class="xai-box">
        <h3 style="color: #33691E; margin-bottom: 15px; font-weight: 800;">🔍 {xai['title']}</h3>
        <div class="xai-content">{xai['description']}</div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown('<p class="section-header">📊 AI Visualization</p>', unsafe_allow_html=True)
    
    tab1, tab2, tab3, tab4 = st.tabs(["🖼️ Original", "🔥 Heatmap", "🎨 Overlay", "📈 Probabilities"])
    
    with tab1:
        st.image(img_resized, use_container_width=True)
    
    with tab2:
        st.image(heatmap_color, use_container_width=True)
        st.info("🔥 Red = High AI attention | Blue = Low attention")
    
    with tab3:
        st.image(overlay_img, use_container_width=True)
        st.success("✅ Combined view showing AI detection areas")
    
    with tab4:
        fig, ax = plt.subplots(figsize=(10, 5))
        
        classes_sorted = [p[0] for p in result['top_predictions']]
        confs_sorted = [p[1] * 100 for p in result['top_predictions']]
        
        colors = ['#2D5F3F', '#3A7F52', '#4CAF50']
        bars = ax.barh(classes_sorted, confs_sorted, color=colors, edgecolor='#1B3A28', linewidth=2)
        
        ax.set_xlabel("Confidence (%)", fontsize=12, fontweight='600', family='Arial')
        ax.set_title("Top 3 Predictions", fontsize=14, fontweight='700', color='#2D5F3F', family='Arial')
        ax.grid(axis='x', alpha=0.3)
        
        for bar, conf in zip(bars, confs_sorted):
            ax.text(conf + 1, bar.get_y() + bar.get_height()/2, 
                   f'{conf:.2f}%', va='center', fontweight='600', family='Arial')
        
        st.pyplot(fig)
    
    st.markdown("---")
    col_dl1, col_dl2 = st.columns(2)
    
    with col_dl1:
        overlay_pil = Image.fromarray(cv2.cvtColor(overlay_img, cv2.COLOR_BGR2RGB))
        buf = io.BytesIO()
        overlay_pil.save(buf, format='PNG')
        
        st.download_button(
            "📷 Download Visualization",
            data=buf.getvalue(),
            file_name="batu_ai_result.png",
            mime="image/png",
            use_container_width=True
        )
    
    with col_dl2:
        report = f"""BaTu.ai - Brain Tumor Analysis Report
{'='*50}

DIAGNOSIS: {result['class'].upper().replace('NOTUMOR', 'NO TUMOR')}
CONFIDENCE: {result['confidence']*100:.2f}%

TOP 3 PREDICTIONS:
{chr(10).join([f"{i+1}. {cls.upper()}: {conf*100:.2f}%" for i, (cls, conf) in enumerate(result['top_predictions'])])}

{xai['description']}

{'='*50}
⚠️ DISCLAIMER: AI-assisted analysis. Consult medical professionals.
"""
        
        st.download_button(
            "📄 Download Report",
            data=report,
            file_name="batu_ai_report.txt",
            mime="text/plain",
            use_container_width=True
        )

else:
    st.info("👆 Upload an MRI scan to begin analysis")

# Footer
st.markdown("""
<div class="footer">
    <h3 class="footer-brand">🧠 <span style="color: white;">Ba</span><span style="color: #4CAF50;">Tu</span><span style="color: #FFD700;">.ai</span></h3>
    <p style="font-size: 1.1rem;">Brain Tumor Detection with AI Technology</p>
    <p style="font-size: 0.95rem; color: #B8E6D5; margin-top: 12px;">
        ⚠️ For educational purposes only. Consult medical professionals.
    </p>
</div>
""", unsafe_allow_html=True)
