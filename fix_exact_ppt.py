"""
In-Place PowerPoint Fixer for Capstone Review 2
-----------------------------------------------
Preserves 100% of the original PPTX theme, master slides, logos, and gradients.
Fixes font sizes, text wrapping, table congestion, and removes all overlaps.
"""

import os
from pptx import Presentation
from pptx.util import Pt, Inches
from pptx.dml.color import RGBColor

INPUT_PPTX = "Capstone_Review_2nov_Gayathri_G_2.pptx"
if not os.path.exists(INPUT_PPTX):
    INPUT_PPTX = "Capstone_Review_2nov_Gayathri_G.pptx"

print(f"Loading presentation from: {INPUT_PPTX}")
prs = Presentation(INPUT_PPTX)

# ==============================================================================
# 1. FIX SLIDE 10: VII. Dataset / Experimental Setup (Eliminate Bottom Overlap)
# ==============================================================================
slide10 = prs.slides[9]
for shape in slide10.shapes:
    if shape.has_text_frame and "Dataset Description" in shape.text_frame.text:
        tf = shape.text_frame
        tf.word_wrap = True
        tf.clear()
        
        content = [
            ("Dataset Description and Source", True),
            ("• Foliar Image Corpus: UCI ML Repository (DOI: 10.24432/C5R013) & Kaggle Agriculture Benchmark; 60 standardized images (15/class) across BLB, Brown Spot, Leaf Smut, and Healthy foliage.", False),
            ("• Epidemiological Field Records: Selvaraj et al. (2026, Elsevier, DOI: 10.1016/j.atech.2026.102248); 4 cropping seasons (2019–2023, Tamil Nadu; 249 rows) tracking Tmax, Tmin, RH, rainfall, and PDI.", False),
            ("Data Collection / Preprocessing", True),
            ("• 224×224 resizing, random horizontal flips, ±15° rotation, and ImageNet standardization.", False),
            ("Experimental Environment", True),
            ("• Python 3.13 / PyTorch 2.x, Torchvision, OpenCV, Scikit-Learn, Streamlit, Matplotlib.", False),
            ("• Zero-Cloud, Edge Optimized: Executes on consumer CPU hardware (43.64 ms latency).", False),
            ("Training, Testing and Validation Strategy", True),
            ("• Stratified 5-Fold Cross-Validation (48 Train / 12 Val per fold) for leaf computer vision.", False),
            ("• Leave-One-Season-Out (LOSO) temporal cross-validation across 249 observation rows.", False),
            ("Evaluation Metrics", True),
            ("• Confusion matrix, Macro Precision (0.9208), Recall (0.9167), F1-Score (0.9171), and LOSO RMSE/MAE.", False),
        ]
        
        for idx, (text, is_header) in enumerate(content):
            p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
            p.text = text
            p.font.name = "Calibri"
            p.font.size = Pt(14 if is_header else 12.5)
            p.font.bold = is_header
            p.space_before = Pt(4 if is_header and idx > 0 else 0)
            p.space_after = Pt(1)

# ==============================================================================
# 2. FIX SLIDE 12: IX. Experimental Results (Table & Text Update)
# ==============================================================================
slide12 = prs.slides[11]
for shape in slide12.shapes:
    if shape.has_text_frame and "Classification Benchmark Performance" in shape.text_frame.text:
        for p in shape.text_frame.paragraphs:
            if "Classification Benchmark Performance" in p.text:
                p.text = "Classification Benchmark Performance (ResNet-50): Stratified 5-Fold CV Mean Accuracy of 91.67% (±0.00%); Macro Precision: 0.9208 | Macro Recall: 0.9167 | Macro F1-Score: 0.9171 across all 4 categories."
                p.font.size = Pt(13)
    if shape.has_table:
        table = shape.table
        results = [
            ("Bacterial Leaf Blight", "0.9333", "0.9333", "0.9333", "15 samples"),
            ("Brown Spot", "0.8750", "0.9333", "0.9032", "15 samples"),
            ("Leaf Smut", "0.8750", "0.9333", "0.9032", "15 samples"),
            ("Healthy Rice Leaf", "1.0000", "0.8667", "0.9286", "15 samples"),
        ]
        for r_idx, row_data in enumerate(results, start=1):
            for c_idx, val in enumerate(row_data):
                table.cell(r_idx, c_idx).text = val
                for p in table.cell(r_idx, c_idx).text_frame.paragraphs:
                    p.font.name = "Calibri"
                    p.font.size = Pt(12)

# ==============================================================================
# 3. FIX SLIDE 13: X. Baseline / Comparative Analysis (Remove Table Congestion)
# ==============================================================================
slide13 = prs.slides[12]
for shape in slide13.shapes:
    if shape.has_table:
        table = shape.table
        # Update p-values
        table.cell(1, 3).text = "−37.50% Error (p = 8.04e-15, Sig.)"
        table.cell(5, 3).text = "−43.13% Error (p = 1.05e-10, Sig.)"
        
        # Apply uniform 10.5pt font across all cells to prevent row height ballooning
        for r_idx, row in enumerate(table.rows):
            for cell in row.cells:
                cell.margin_left = Inches(0.04)
                cell.margin_right = Inches(0.04)
                cell.margin_top = Inches(0.02)
                cell.margin_bottom = Inches(0.02)
                for p in cell.text_frame.paragraphs:
                    p.font.name = "Calibri"
                    p.font.size = Pt(11 if r_idx == 0 else 10)
                    p.font.bold = (r_idx == 0 or "Sig." in p.text)

    # Reposition the bottom takeaway text box so it never collides with the table
    if shape.has_text_frame and "Improvement Achieved" in shape.text_frame.text:
        shape.top = Inches(5.95)
        for p in shape.text_frame.paragraphs:
            p.font.name = "Calibri"
            p.font.size = Pt(11.5)
            p.space_before = Pt(1)
            p.space_after = Pt(1)

# ==============================================================================
# 4. FIX SLIDE 14: XI. Results and Discussion (Uniform Font, No Clipping)
# ==============================================================================
slide14 = prs.slides[13]
for shape in slide14.shapes:
    if shape.has_text_frame and "Interpretation of Results" in shape.text_frame.text:
        tf = shape.text_frame
        tf.word_wrap = True
        tf.clear()
        
        discussion = [
            ("Interpretation of Results", True),
            ("• Resolution of Seasonal Breakdown: Kharif and Rabi seasons differ markedly in diurnal thermal dynamics and morning humidity; adding phenological stage multipliers stops the model from overfitting to temporal seasonal confounders.", False),
            ("Analysis of Key Findings", True),
            ("• Superior Accuracy-Explainability Tradeoff: Unlike the base paper which sacrificed predictive power (R² dropped to 0.35–0.44) for linear interpretability, Layer-4 Grad-CAM delivers visual proof without degrading deep neural network accuracy.", False),
            ("• Agronomic Realism in Yield Loss Formulation: Modeling sink-capacity floret sterility at Panicle Initiation (1.45×) and Flowering (1.60×) accurately captures biological realities where late infections destroy harvestable yield far more severely.", False),
            ("Validation of Research Objectives", True),
            ("• 91.67% Stratified CV accuracy with Grad-CAM lesion localization; LOSO error reduced by 37.5%–45.5% over the base paper; full pipeline deployed as an edge Streamlit dashboard.", False),
            ("Strengths and Limitations", True),
            ("• Strengths: 43.64 ms CPU inference; explainable by design; ICAR-aligned advisory output.", False),
            ("• Limitations: Evaluated on 4 major foliar pathology classes; camera optical variations (daylight glare, shadows) require standard autofocus photography.", False)
        ]
        
        for idx, (text, is_header) in enumerate(discussion):
            p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
            p.text = text
            p.font.name = "Calibri"
            p.font.size = Pt(14 if is_header else 12)
            p.font.bold = is_header
            p.space_before = Pt(4 if is_header and idx > 0 else 0)
            p.space_after = Pt(1)

OUTPUT_FILE = "Capstone_Review_2nov_Gayathri_G_FinalFixed.pptx"
prs.save(OUTPUT_FILE)
print(f"Successfully generated clean fixed PPTX: {OUTPUT_FILE}")