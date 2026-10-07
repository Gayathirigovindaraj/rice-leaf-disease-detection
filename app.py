"""
RiceGuard XAI: Explainable AI-Based Early Warning System
for Rice Disease & Yield Loss Prediction in Indian Agriculture
===============================================================
Streamlit Web Application integrating:
  1. Deep CNN Disease Diagnosis (ResNet-50)
  2. Visual Explainability via Grad-CAM (Neuron activation maps)
  3. Image & CAM-guided Canopy Severity Estimation (IRRI SES / ICAR scale)
  4. Stage-Dependent Agronomic Yield Loss Forecasting & ICAR Advisories
"""

import os
import io
import json
from pathlib import Path
from typing import Dict, Any, Tuple

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
import torch
import torch.nn.functional as F

# Import core project modules
from gradcam import (
    GradCAM,
    RICE_DISEASE_CLASSES,
    preprocess_image,
    overlay_cam_on_image,
    load_model_checkpoint,
    create_synthetic_rice_leaf_image
)
from yield_predictor import (
    calculate_severity_score,
    predict_yield_loss,
    IRRI_SEVERITY_SCALE,
    STAGE_SENSITIVITY,
    PATHOGEN_PROFILES
)


# =====================================================================
# Page Configuration & Custom CSS Design
# =====================================================================
st.set_page_config(
    page_title="RiceGuard XAI | Rice Disease & Yield Loss Early Warning System",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern styling
st.markdown("""
<style>
    /* Metric Card Styling */
    div[data-testid="stMetricValue"] {
        font-size: 1.65rem !important;
        font-weight: 700 !important;
        color: #1b5e20;
    }
    div[data-testid="stMetricLabel"] {
        font-size: 0.95rem !important;
        font-weight: 600 !important;
        color: #37474f;
    }
    
    /* Header Banner */
    .main-header {
        background: linear-gradient(135deg, #1b5e20 0%, #2e7d32 50%, #388e3c 100%);
        padding: 24px 28px;
        border-radius: 12px;
        color: white;
        margin-bottom: 24px;
        box-shadow: 0 4px 12px rgba(27, 94, 32, 0.15);
    }
    .main-header h1 {
        color: white !important;
        font-size: 2.1rem !important;
        margin-bottom: 6px !important;
        font-weight: 800 !important;
    }
    .main-header p {
        color: #e8f5e9 !important;
        font-size: 1.05rem !important;
        margin-bottom: 0px !important;
    }

    /* Risk Badges */
    .risk-badge {
        display: inline-block;
        padding: 10px 18px;
        border-radius: 8px;
        font-weight: 700;
        font-size: 1.05rem;
        text-align: center;
        margin-top: 6px;
        margin-bottom: 12px;
        width: 100%;
    }
    .risk-low {
        background-color: #e8f5e9;
        color: #2e7d32;
        border: 2px solid #a5d6a7;
    }
    .risk-moderate {
        background-color: #fffde7;
        color: #f57f17;
        border: 2px solid #fff59d;
    }
    .risk-high {
        background-color: #fff3e0;
        color: #e65100;
        border: 2px solid #ffcc80;
    }
    .risk-critical {
        background-color: #ffebee;
        color: #c62828;
        border: 2px solid #ef9a9a;
    }

    /* Card Box */
    .advisory-card {
        background-color: #f9fbe7;
        border-left: 5px solid #689f38;
        padding: 16px;
        border-radius: 4px;
        margin-bottom: 14px;
    }
    .advisory-card h4 {
        margin-top: 0px;
        color: #33691e;
    }
</style>
""", unsafe_allow_html=True)


# =====================================================================
# Model Caching
# =====================================================================
@st.cache_resource(show_spinner=False)
def get_model(checkpoint_path: str = "best_rice_model.pth", device_str: str = "cpu"):
    """Cache PyTorch model instance in memory for fast interactive inference."""
    device = torch.device(device_str)
    model = load_model_checkpoint(
        checkpoint_path=checkpoint_path,
        num_classes=len(RICE_DISEASE_CLASSES),
        device=device
    )
    return model


# =====================================================================
# Sidebar: Controls & Field Parameter Configurations
# =====================================================================
with st.sidebar:
    st.image("https://img.icons8.com/color/96/paddy.png", width=64)
    st.title("Field Diagnostics")
    st.caption("National Rice Research Institute / TNAU Benchmark Alignment")

    st.subheader("1. Leaf Canopy Image")
    input_method = st.radio(
        "Image Input Source:",
        ["Upload Rice Leaf Photo", "Use Built-In Demo Sample"],
        index=1
    )

    uploaded_file = None
    if input_method == "Upload Rice Leaf Photo":
        uploaded_file = st.file_uploader(
            "Upload Leaf Image (JPG, JPEG, PNG)",
            type=["jpg", "jpeg", "png"],
            help="High-contrast close-up photo of symptomatic or healthy rice leaf blade."
        )
    else:
        demo_image_path = "sample_rice_leaf.jpg"
        if not os.path.exists(demo_image_path):
            create_synthetic_rice_leaf_image(demo_image_path)
        st.info("Loaded built-in symptomatic rice leaf sample with foliar lesion spots.")

    st.markdown("---")
    st.subheader("2. Phenological Growth Stage")
    stage_options = [
        "Seedling",
        "Tillering",
        "Panicle Initiation",
        "Booting",
        "Flowering",
        "Milking / Grain Filling",
        "Dough / Maturity"
    ]
    selected_stage = st.selectbox(
        "Crop Development Stage:",
        stage_options,
        index=2,
        help="Panicle Initiation and Flowering exhibit the highest physiological sensitivity to floret sterility and sink disruption."
    )

    st.markdown("---")
    st.subheader("3. Field Microclimate")
    temp_c = st.slider(
        "Ambient Temperature (°C):",
        min_value=15.0,
        max_value=45.0,
        value=28.0,
        step=0.5,
        help="Optimal fungal and bacterial virulence occurs between 22°C - 34°C."
    )
    rh_pct = st.slider(
        "Relative Humidity (%):",
        min_value=30.0,
        max_value=100.0,
        value=85.0,
        step=1.0,
        help="Relative humidity >80-85% significantly accelerates fungal sporulation and lesion expansion."
    )
    rainfall_mm = st.slider(
        "Recent Rainfall (mm, 24-48h):",
        min_value=0.0,
        max_value=100.0,
        value=15.0,
        step=1.0,
        help="Rainfall provides free leaf wetness required for spore germination and bacterial droplet dispersal."
    )

    st.markdown("---")
    with st.expander("Advanced XAI & Model Settings", expanded=False):
        checkpoint_file = st.text_input("Checkpoint File:", value="best_rice_model.pth")
        alpha_transparency = st.slider("Heatmap Alpha Opacity:", min_value=0.2, max_value=0.8, value=0.52, step=0.02)
        cam_threshold = st.slider("CAM Lesion Threshold:", min_value=0.20, max_value=0.60, value=0.40, step=0.05)
        st.caption("Target Conv Layer: `ResNet50.layer4[-1]` (Bottleneck)")

    st.markdown("---")
    run_button = st.button("Run Early Warning Diagnosis", type="primary", use_container_width=True)


# =====================================================================
# Main Dashboard Header
# =====================================================================
st.markdown("""
<div class="main-header">
    <h1>RiceGuard XAI | Early Warning & Yield Loss Prediction System</h1>
    <p>Explainable Deep Learning Diagnosis (Grad-CAM) &bull; Quantitative Lesion Assessment (IRRI SES) &bull; Stage-Dependent Agronomic Damage Forecasting (ICAR Extension)</p>
</div>
""", unsafe_allow_html=True)


# =====================================================================
# Image Loading & Preprocessing
# =====================================================================
image_rgb: Optional[np.ndarray] = None
image_name: str = "sample_rice_leaf"

if input_method == "Upload Rice Leaf Photo" and uploaded_file is not None:
    try:
        pil_image = Image.open(uploaded_file).convert("RGB")
        image_rgb = np.array(pil_image)
        image_name = Path(uploaded_file.name).stem
    except Exception as e:
        st.error(f"Error loading uploaded image: {e}")
elif input_method == "Use Built-In Demo Sample":
    demo_path = "sample_rice_leaf.jpg"
    if not os.path.exists(demo_path):
        create_synthetic_rice_leaf_image(demo_path)
    pil_image = Image.open(demo_path).convert("RGB")
    image_rgb = np.array(pil_image)
    image_name = "demo_sample_rice_leaf"


if image_rgb is None:
    st.info("Please upload a rice leaf photo in the sidebar or select 'Use Built-In Demo Sample' to begin diagnosis.")
    st.stop()


# =====================================================================
# Pipeline Inference Execution
# =====================================================================
device_str = "cuda" if torch.cuda.is_available() else "cpu"
model = get_model(checkpoint_path=checkpoint_file, device_str=device_str)

with st.spinner("Executing ResNet-50 inference, computing Grad-CAM gradients, and calculating agronomic loss..."):
    # 1. Target layer & Grad-CAM initialization
    target_layer = model.layer4[-1]
    grad_cam = GradCAM(model=model, target_layer=target_layer)

    # 2. Image transformation for CNN
    h_orig, w_orig = image_rgb.shape[:2]
    pil_input = Image.fromarray(image_rgb)
    input_tensor, _ = preprocess_image(pil_input, image_size=224, device=torch.device(device_str))

    # 3. Model forward pass & CAM generation
    cam_heatmap, pred_class_idx, pred_confidence = grad_cam.generate_cam(
        input_tensor=input_tensor,
        target_class=None
    )

    # 4. Compute full probability distribution
    with torch.no_grad():
        logits = model(input_tensor)
        probs = F.softmax(logits, dim=1).squeeze().cpu().numpy()

    class_probs = {
        RICE_DISEASE_CLASSES[i]: float(probs[i])
        for i in range(len(RICE_DISEASE_CLASSES))
    }
    predicted_disease = RICE_DISEASE_CLASSES[pred_class_idx]

    # 5. Visual blending
    overlay_rgb, heatmap_rgb = overlay_cam_on_image(
        img_rgb=image_rgb,
        cam=cam_heatmap,
        alpha=alpha_transparency,
        colormap=cv2.COLORMAP_JET
    )

    # 6. Quantitative severity score (IRRI SES)
    severity_dict = calculate_severity_score(
        image_rgb=image_rgb,
        cam_heatmap=cam_heatmap,
        cam_threshold=cam_threshold
    )

    # 7. Agronomic yield loss prediction
    yield_dict = predict_yield_loss(
        disease_name=predicted_disease,
        severity_input=severity_dict["affected_percentage"],
        crop_stage=selected_stage,
        temperature_c=temp_c,
        relative_humidity_pct=rh_pct,
        rainfall_mm=rainfall_mm
    )

    # Clean up hooks
    grad_cam.remove_hooks()


# =====================================================================
# Dashboard Row 1: Key Performance Metrics Cards
# =====================================================================
m_col1, m_col2, m_col3, m_col4 = st.columns(4)

with m_col1:
    st.metric(
        label="Predicted Diagnosis",
        value=predicted_disease,
        delta=f"{pred_confidence * 100:.1f}% Confidence"
    )

with m_col2:
    st.metric(
        label="Affected Leaf Area",
        value=f"{severity_dict['affected_percentage']:.1f}%",
        delta=f"IRRI Grade {severity_dict['severity_grade']} ({severity_dict['severity_category']})"
    )

with m_col3:
    st.metric(
        label="Expected Yield Loss",
        value=f"{yield_dict['expected_yield_loss_pct']:.1f}%",
        delta=f"Range: {yield_dict['yield_loss_range_pct'][0]:.1f}% - {yield_dict['yield_loss_range_pct'][1]:.1f}%"
    )

with m_col4:
    risk_tier = yield_dict["risk_classification"]
    badge_class = "risk-low"
    if "Moderate" in risk_tier:
        badge_class = "risk-moderate"
    elif "High" in risk_tier:
        badge_class = "risk-high"
    elif "Critical" in risk_tier:
        badge_class = "risk-critical"

    st.markdown(f"**Action Alert Tier:**")
    st.markdown(f'<div class="risk-badge {badge_class}">{risk_tier.upper()}</div>', unsafe_allow_html=True)


# =====================================================================
# Dashboard Row 2: Dynamic Alert Callout
# =====================================================================
if "Critical" in risk_tier:
    st.error(
        f"🚨 **CRITICAL EPIDEMIC WARNING:** Pathogen '{predicted_disease}' at growth stage '{selected_stage}' poses severe yield reduction risk ({yield_dict['expected_yield_loss_pct']:.1f}%). Immediate agrochemical intervention is required to avoid panicle choking / spikelet sterility."
    )
elif "High" in risk_tier:
    st.warning(
        f"⚠️ **HIGH RISK ALERT:** Substantial canopy damage detected ({severity_dict['affected_percentage']:.1f}%). Disease pressure is exacerbated by microclimate conditions ({temp_c}°C, {rh_pct}% RH). Prepare recommended chemical spray within 24-48 hours."
    )
elif "Moderate" in risk_tier:
    st.warning(
        f"⚠️ **MODERATE RISK NOTICE:** Symptoms are actively spreading across the leaf canopy (IRRI Grade {severity_dict['severity_grade']}). Implement cultural moisture regulation and prepare preventative spray."
    )
else:
    st.success(
        f"✅ **LOW RISK / HEALTHY CANOPY:** Minimal foliar damage observed. Field conditions remain below pathogen economic threshold levels. Continue standard agronomic surveillance."
    )


# =====================================================================
# Dashboard Row 3: Visual Diagnostic Center (Tri-Panel Comparison)
# =====================================================================
st.markdown("### Visual Diagnostic Center & Explainable AI Localization")

v_col1, v_col2, v_col3 = st.columns(3)

with v_col1:
    st.markdown("**1. Original Leaf Image**")
    st.image(image_rgb, caption=f"Source: {image_name} ({w_orig}x{h_orig} px)", use_container_width=True)

with v_col2:
    st.markdown("**2. Raw Grad-CAM Activation Map**")
    # Resize heatmap to original for display
    heatmap_display = cv2.resize(heatmap_rgb, (w_orig, h_orig))
    st.image(heatmap_display, caption="Neuron Saliency (JET: Blue=Background, Red=Lesion)", use_container_width=True)

with v_col3:
    st.markdown("**3. Alpha-Blended XAI Overlay**")
    overlay_display = cv2.resize(overlay_rgb, (w_orig, h_orig))
    st.image(overlay_display, caption=f"Overlay Blend (Opacity: {alpha_transparency:.2f})", use_container_width=True)


# =====================================================================
# Dashboard Row 4: Classification Distribution & Yield Loss Gauge
# =====================================================================
st.markdown("---")
c_col1, c_col2 = st.columns(2)

with c_col1:
    st.markdown("#### Disease Classification Probabilities")
    df_probs = pd.DataFrame({
        "Disease Category": list(class_probs.keys()),
        "Model Probability (%)": [p * 100.0 for p in class_probs.values()]
    }).sort_values("Model Probability (%)", ascending=True)

    st.bar_chart(
        df_probs,
        x="Disease Category",
        y="Model Probability (%)",
        color="#2e7d32"
    )

with c_col2:
    st.markdown("#### Agronomic Yield Loss Forecast Range")
    exp_loss = yield_dict["expected_yield_loss_pct"]
    min_loss, max_loss = yield_dict["yield_loss_range_pct"]

    st.write(f"**Expected Mean Yield Loss:** `{exp_loss:.1f}%` of harvestable grain yield")
    st.progress(float(min(1.0, exp_loss / 100.0)))
    st.caption(f"Confidence Range: **{min_loss:.1f}%** (conservative) to **{max_loss:.1f}%** (severe epidemic scenario)")

    st.markdown(f"""
    - **Crop Growth Stage Sensitivity:** `{yield_dict['stage_sensitivity_factor']:.2f}x` multiplier ({selected_stage})
    - **Microclimate Risk Multiplier:** `{yield_dict['weather_risk_multiplier']:.2f}x` multiplier
    - **Canopy Affected Ratio:** `{severity_dict['lesion_pixels']:,}` diseased pixels / `{severity_dict['total_leaf_pixels']:,}` leaf pixels
    """)


# =====================================================================
# Dashboard Row 5: Extension & Management Advisory Section
# =====================================================================
st.markdown("---")
st.markdown("### Targeted ICAR & IRRI Agronomic Extension Advisories")

tab1, tab2, tab3 = st.tabs([
    "💊 Recommended Agrochemical Sprays",
    "🚜 Cultural & Nutrient Management",
    "🔬 Pathological & Microclimate Diagnostics"
])

adv = yield_dict["icar_management_advisory"]

with tab1:
    st.markdown("""
    <div class="advisory-card">
        <h4>Official ICAR / State Agricultural University Agrochemical Prescription</h4>
    """, unsafe_allow_html=True)
    st.info(f"**Recommended Spray Formulation:**\n\n{adv['chemical']}")
    st.markdown("""
    **Spray Guidelines:**
    - Use 200–250 liters of spray volume per acre with a hollow cone nozzle for thorough foliar coverage.
    - Spray in early morning or late afternoon to avoid drift and high evaporative loss.
    - If rainfall occurs within 3 hours of application, repeat spray with an approved non-ionic wetting agent (spreader/sticker @ 0.5 mL/L).
    </div>
    """, unsafe_allow_html=True)

with tab2:
    st.markdown("""
    <div class="advisory-card">
        <h4>Agronomic Cultural, Water, and Nitrogen Regulation Practices</h4>
    """, unsafe_allow_html=True)
    st.success(f"**Cultural & Nutrient Action:**\n\n{adv['cultural']}")
    st.markdown("""
    **Standard Extension Protocol:**
    - **Nitrogen Management:** Immediately suspend top-dressing of urea during active disease spread; excess free nitrogen in leaf sheaths drastically lowers plant tissue resistance.
    - **Water Regulation:** Drain standing floodwater for 24–48 hours to aerate the canopy microclimate, except during blast outbreaks where a shallow (2–3 cm) water layer should be maintained.
    - **Sanitation:** Remove collateral hosts, wild rice weeds (*Echinochloa* spp.), and blighted crop residues from field bunds.
    </div>
    """, unsafe_allow_html=True)

with tab3:
    st.markdown("#### Pathogen Microclimate Diagnostics & Virulence Factors")
    if yield_dict["weather_diagnostic_notes"]:
        st.write("**Active Environmental Disease Triggers:**")
        for note in yield_dict["weather_diagnostic_notes"]:
            st.markdown(f"- 🌡️ {note}")
    else:
        st.write("Ambient weather conditions are currently outside peak epidemic acceleration thresholds.")

    # Show IRRI scale table reference
    with st.expander("View Standard IRRI SES Foliar Severity Scale (Reference)", expanded=False):
        df_irri = pd.DataFrame(IRRI_SEVERITY_SCALE)
        st.dataframe(df_irri, use_container_width=True)


# =====================================================================
# Dashboard Row 6: Report Export & Download Center
# =====================================================================
st.markdown("---")
st.markdown("### Export Diagnostic & Early Warning Advisory Report")

report_data = {
    "project": "RiceGuard XAI Early Warning & Yield Loss Prediction System",
    "image_source": image_name,
    "growth_stage": selected_stage,
    "microclimate": {
        "temperature_c": temp_c,
        "relative_humidity_pct": rh_pct,
        "rainfall_mm": rainfall_mm
    },
    "diagnosis": {
        "pathogen": predicted_disease,
        "confidence_pct": round(float(pred_confidence * 100), 2),
        "class_probabilities": class_probs
    },
    "severity": severity_dict,
    "yield_loss_forecast": yield_dict
}

json_str = json.dumps(report_data, indent=2)

txt_report = f"""================================================================================
 ICAR-IRRI RICE DISEASE EARLY WARNING & CROP DAMAGE ADVISORY REPORT
================================================================================
Date/Run: Generated via RiceGuard XAI Dashboard
Image Source: {image_name}
Phenological Growth Stage: {selected_stage}

1. DIAGNOSIS & EXPLAINABILITY
   - Detected Pathogen: {predicted_disease}
   - Model Confidence: {pred_confidence*100:.2f}%
   - Explainability: Grad-CAM (Target: ResNet50.layer4[-1])

2. CANOPY DAMAGE (IRRI / ICAR SCALE)
   - Affected Leaf Area: {severity_dict['affected_percentage']:.2f}%
   - Severity Grade: Grade {severity_dict['severity_grade']} ({severity_dict['severity_category']})
   - Diagnostic Description: {severity_dict['grade_description']}

3. YIELD LOSS FORECAST
   - Expected Yield Loss: {yield_dict['expected_yield_loss_pct']:.1f}%
   - Confidence Range: [{yield_dict['yield_loss_range_pct'][0]:.1f}% - {yield_dict['yield_loss_range_pct'][1]:.1f}%]
   - Risk Action Level: {yield_dict['risk_classification']}
   - Stage Vulnerability Multiplier: {yield_dict['stage_sensitivity_factor']:.2f}x
   - Environmental Risk Multiplier: {yield_dict['weather_risk_multiplier']:.2f}x

4. ICAR EXTENSION MANAGEMENT ADVISORY
   - Agrochemical: {adv['chemical']}
   - Cultural/Nutrient: {adv['cultural']}
================================================================================
"""

col_d1, col_d2 = st.columns(2)
with col_d1:
    st.download_button(
        label="Download Advisory Report (JSON)",
        data=json_str,
        file_name=f"riceguard_advisory_report_{image_name}.json",
        mime="application/json",
        use_container_width=True
    )
with col_d2:
    st.download_button(
        label="Download Advisory Report (Text File)",
        data=txt_report,
        file_name=f"riceguard_advisory_report_{image_name}.txt",
        mime="text/plain",
        use_container_width=True
    )

st.caption("Powered by PyTorch, OpenCV, ResNet-50 & Streamlit. Aligned with ICAR-NRRI Cuttack & IRRI Rice Knowledge Bank Standards.")
