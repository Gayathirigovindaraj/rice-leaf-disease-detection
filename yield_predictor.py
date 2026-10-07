"""
Yield Predictor & Agronomic Advisory Engine for Rice Crops
===========================================================
Integrates:
  1. Image & CAM-guided foliar disease severity estimation (IRRI SES / ICAR scale).
  2. Agronomic crop-loss prediction engine modeling stage-dependent vulnerability.
  3. ICAR & IRRI compliant chemical and cultural disease management advisories.
"""

from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import cv2


# =====================================================================
# 1. Image & CAM-Guided Disease Severity Estimation Engine
# =====================================================================

# IRRI Standard Evaluation System (SES) / ICAR Rice Pathology Grading Scale
IRRI_SEVERITY_SCALE = [
    {"grade": 0, "min_pct": 0.0,  "max_pct": 0.0,   "category": "Immune / Healthy", "description": "No visible lesions"},
    {"grade": 1, "min_pct": 0.01, "max_pct": 10.0,  "category": "Mild",             "description": "Small lesions covering <10% of leaf area"},
    {"grade": 3, "min_pct": 10.01,"max_pct": 25.0,  "category": "Moderate",         "description": "Typical lesions covering 10-25% of leaf area"},
    {"grade": 5, "min_pct": 25.01,"max_pct": 50.0,  "category": "High",             "description": "Coalescing lesions covering 26-50% of leaf area"},
    {"grade": 7, "min_pct": 50.01,"max_pct": 75.0,  "category": "Severe",           "description": "Extensive necrosis covering 51-75% of leaf area"},
    {"grade": 9, "min_pct": 75.01,"max_pct": 100.0, "category": "Very Severe",      "description": "Complete leaf desiccation/collapse (>75%)"}
]


def map_percentage_to_grade(percentage: float) -> Tuple[int, str, str]:
    """
    Map an affected leaf percentage to the official IRRI SES / ICAR severity grade.
    """
    pct = max(0.0, min(100.0, float(percentage)))
    if pct <= 0.001:
        return 0, "Immune / Healthy", "No visible lesions"

    for level in IRRI_SEVERITY_SCALE:
        if level["grade"] == 0:
            continue
        if level["min_pct"] <= pct <= level["max_pct"]:
            return level["grade"], level["category"], level["description"]

    return 9, "Very Severe", "Complete leaf desiccation/collapse (>75%)"


def segment_rice_leaf(image_rgb: np.ndarray) -> np.ndarray:
    """
    Segment rice leaf canopy/blade against background using HSV color thresholds.
    """
    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)

    # Green, yellow-green, and chlorotic leaf tissue
    # Hue: ~20 to 90 covers healthy green, yellowish chlorosis, and pale senescence
    lower_leaf = np.array([15, 30, 30], dtype=np.uint8)
    upper_leaf = np.array([95, 255, 255], dtype=np.uint8)
    mask1 = cv2.inRange(hsv, lower_leaf, upper_leaf)

    # Brown, tan, and necrotic lesion portions belonging to the leaf surface
    lower_brown = np.array([8, 30, 25], dtype=np.uint8)
    upper_brown = np.array([25, 255, 200], dtype=np.uint8)
    mask2 = cv2.inRange(hsv, lower_brown, upper_brown)

    leaf_mask = cv2.bitwise_or(mask1, mask2)

    # Morphological noise cleanup (fill small holes in leaf blade)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    leaf_mask = cv2.morphologyEx(leaf_mask, cv2.MORPH_CLOSE, kernel)
    leaf_mask = cv2.morphologyEx(leaf_mask, cv2.MORPH_OPEN, kernel)

    return leaf_mask


def segment_lesion_by_color(image_rgb: np.ndarray, leaf_mask: np.ndarray) -> np.ndarray:
    """
    Extract symptomatic necrotic and chlorotic lesion pixels strictly within the leaf mask.
    """
    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)

    # 1. Dark brown necrotic spot centers (typical of Brown Spot and Sheath Blight)
    lower_necrotic = np.array([5, 35, 20], dtype=np.uint8)
    upper_necrotic = np.array([24, 255, 175], dtype=np.uint8)
    mask_necrotic = cv2.inRange(hsv, lower_necrotic, upper_necrotic)

    # 2. Bleached / greyish spindle blast lesion centers & bacterial blight streaks
    lower_bleached = np.array([0, 0, 70], dtype=np.uint8)
    upper_bleached = np.array([180, 50, 220], dtype=np.uint8)
    mask_bleached = cv2.inRange(hsv, lower_bleached, upper_bleached)

    # 3. Yellow/amber chlorotic halo surrounding active fungal/bacterial infections
    lower_halo = np.array([18, 75, 120], dtype=np.uint8)
    upper_halo = np.array([32, 255, 255], dtype=np.uint8)
    mask_halo = cv2.inRange(hsv, lower_halo, upper_halo)

    combined_lesion = cv2.bitwise_or(mask_necrotic, mask_bleached)
    combined_lesion = cv2.bitwise_or(combined_lesion, mask_halo)

    # Strict intersection with the leaf blade
    lesion_in_leaf = cv2.bitwise_and(combined_lesion, leaf_mask)
    return lesion_in_leaf


def calculate_severity_score(
    image_rgb: np.ndarray,
    cam_heatmap: Optional[np.ndarray] = None,
    cam_threshold: float = 0.40
) -> Dict[str, Union[float, int, str]]:
    """
    Calculate the percentage of affected leaf area (0% to 100%) and map into IRRI/ICAR grades.

    Args:
        image_rgb: Input RGB image of rice leaf as uint8 numpy array [H, W, 3].
        cam_heatmap: Optional 2D normalized Grad-CAM activation array [H_cam, W_cam] in [0, 1].
        cam_threshold: Minimum CAM activation value considered symptomatic (default: 0.40).

    Returns:
        dict containing:
            - affected_percentage: float (0.0 to 100.0)
            - severity_grade: int (0, 1, 3, 5, 7, 9)
            - severity_category: str (e.g., 'Moderate', 'Severe')
            - grade_description: str (e.g., 'Typical lesions covering 10-25%')
            - total_leaf_pixels: int
            - lesion_pixels: int
            - estimation_mode: str ('CAM-Guided Segmentation' or 'Color-Morphology Segmentation')
    """
    if image_rgb.dtype != np.uint8:
        if np.max(image_rgb) <= 1.0:
            image_rgb = np.uint8(255.0 * image_rgb)
        else:
            image_rgb = np.uint8(image_rgb)

    h, w = image_rgb.shape[:2]
    leaf_mask = segment_rice_leaf(image_rgb)
    leaf_pixel_count = int(np.count_nonzero(leaf_mask))

    # If background segmentation fails or image is completely filled, fallback to whole frame
    if leaf_pixel_count < (0.05 * h * w):
        leaf_mask = np.full((h, w), 255, dtype=np.uint8)
        leaf_pixel_count = h * w

    if cam_heatmap is not None:
        # Resize CAM heatmap to match image dimensions
        cam_resized = cv2.resize(cam_heatmap, (w, h), interpolation=cv2.INTER_LINEAR)
        cam_normalized = np.clip(cam_resized, 0.0, 1.0)

        # High activation region within the segmented leaf
        cam_active_mask = np.uint8(cam_normalized >= cam_threshold) * 255
        lesion_mask = cv2.bitwise_and(cam_active_mask, leaf_mask)

        # Refine by color so purely healthy green tissue in broad CAM receptive fields is omitted
        color_lesion_mask = segment_lesion_by_color(image_rgb, leaf_mask)
        # Hybrid blend: union of color lesions and high-confidence CAM activations
        hybrid_lesion = cv2.bitwise_and(lesion_mask, color_lesion_mask)
        # If hybrid is too sparse, fall back to weighted CAM intersection
        if np.count_nonzero(hybrid_lesion) > 0.05 * np.count_nonzero(lesion_mask):
            final_lesion_mask = hybrid_lesion
        else:
            final_lesion_mask = lesion_mask

        mode = "CAM-Guided Segmentation"
    else:
        final_lesion_mask = segment_lesion_by_color(image_rgb, leaf_mask)
        mode = "Color-Morphology Segmentation"

    lesion_pixel_count = int(np.count_nonzero(final_lesion_mask))
    affected_pct = (lesion_pixel_count / max(1, leaf_pixel_count)) * 100.0
    affected_pct = float(np.clip(affected_pct, 0.0, 100.0))

    grade, category, desc = map_percentage_to_grade(affected_pct)

    return {
        "affected_percentage": round(affected_pct, 2),
        "severity_grade": grade,
        "severity_category": category,
        "grade_description": desc,
        "total_leaf_pixels": leaf_pixel_count,
        "lesion_pixels": lesion_pixel_count,
        "estimation_mode": mode
    }


# =====================================================================
# 2. Agronomic Yield Loss Estimation Engine
# =====================================================================

# Crop Growth Stage Sensitivity Multipliers (IRRI / ICAR Rice Pathology)
# Panicle initiation and flowering exhibit maximum physiological vulnerability.
STAGE_SENSITIVITY: Dict[str, float] = {
    "seedling": 0.55,
    "tillering": 0.75,
    "panicle initiation": 1.35,
    "booting": 1.30,
    "flowering": 1.45,
    "heading": 1.35,
    "milking / grain filling": 0.80,
    "dough / maturity": 0.30
}

# Empirical Damage Slopes and Vulnerability Baselines by Pathogen
# References: Savary et al. (2000, 2006); Teng (1986); IRRI Rice Knowledge Bank
PATHOGEN_PROFILES: Dict[str, Dict] = {
    "healthy": {
        "common_name": "Healthy Rice Leaf (No Pathogen Detected)",
        "damage_slope": 0.0,
        "max_possible_loss": 0.0,
        "favorable_rh": (0.0, 100.0),
        "favorable_temp": (0.0, 50.0),
        "advisory": {
            "chemical": "No chemical fungicide or antibiotic application required. Maintain routine scouting.",
            "cultural": "Continue standard water management (2-5 cm depth) and split fertilizer dosing according to crop stage."
        }
    },
    "blast": {
        "common_name": "Rice Blast (Pyricularia oryzae)",
        "damage_slope": 0.95,      # High virulence; induces direct spikelet sterility & panicle choking
        "max_possible_loss": 90.0,
        "favorable_rh": (85.0, 100.0),
        "favorable_temp": (20.0, 28.0),
        "advisory": {
            "chemical": "Spray Tricyclazole 75% WP @ 0.6 g/L or Isoprothiolane 40% EC @ 1.5 mL/L or Kasugamycin 3% SL @ 2.0 mL/L.",
            "cultural": "Avoid excessive top-dressing of nitrogenous fertilizers. Maintain uniform 2-3 cm water level; avoid draining field completely during blast epidemics."
        }
    },
    "bacterial leaf blight": {
        "common_name": "Bacterial Leaf Blight (Xanthomonas oryzae pv. oryzae)",
        "damage_slope": 0.72,      # Severe photosynthesis disruption; flag leaf destruction leads to chaffy grains
        "max_possible_loss": 65.0,
        "favorable_rh": (80.0, 100.0),
        "favorable_temp": (25.0, 34.0),
        "advisory": {
            "chemical": "Spray Streptocycline @ 0.1 g/L + Copper Oxychloride 50% WP @ 2.5 g/L or Plantomycin @ 1.0 g/L.",
            "cultural": "Drain standing water from field for 48 hours. Withhold nitrogen top-dressing until lesion margins stop expanding. Apply Potash (MOP) @ 15 kg/acre to strengthen cell walls."
        }
    },
    "brown spot": {
        "common_name": "Brown Spot (Bipolaris oryzae)",
        "damage_slope": 0.48,      # Moderate damage slope; chronic nutrient stress pathogen
        "max_possible_loss": 45.0,
        "favorable_rh": (80.0, 95.0),
        "favorable_temp": (24.0, 32.0),
        "advisory": {
            "chemical": "Spray Propiconazole 25% EC @ 1.0 mL/L or Mancozeb 75% WP @ 2.0 g/L or Azoxystrobin 18.2% + Difenoconazole 11.4% SC @ 1.0 mL/L.",
            "cultural": "Correct soil potash and micronutrient deficiencies (foliar spray of 0.5% ZnSO4 + 1.0% Urea). Avoid moisture stress periods."
        }
    },
    "sheath blight": {
        "common_name": "Sheath Blight (Rhizoctonia solani)",
        "damage_slope": 0.62,      # Disrupts vascular transport; causes lodging and grain filling failure
        "max_possible_loss": 55.0,
        "favorable_rh": (85.0, 100.0),
        "favorable_temp": (26.0, 32.0),
        "advisory": {
            "chemical": "Spray Hexaconazole 5% EC @ 2.0 mL/L or Validamycin 3% L @ 2.5 mL/L or Thifluzamide 24% SC @ 0.75 mL/L targeting lower leaf sheaths.",
            "cultural": "Remove weeds and infected stubble around bunds. Maintain wider planting spacing if replanting; avoid dense canopy over-fertilization."
        }
    }
}


def normalize_disease_key(disease_input: str) -> str:
    """Normalize user disease string to match registered pathogen profile keys."""
    d = disease_input.strip().lower()
    if "healthy" in d:
        return "healthy"
    elif "blast" in d:
        return "blast"
    elif "bacterial" in d or "blight" in d and "sheath" not in d:
        return "bacterial leaf blight"
    elif "brown" in d or "spot" in d or "smut" in d:
        return "brown spot"
    elif "sheath" in d:
        return "sheath blight"
    return "brown spot"


def normalize_growth_stage(stage_input: str) -> Tuple[str, float]:
    """Normalize growth stage string and return standard key + sensitivity multiplier."""
    s = stage_input.strip().lower()
    for stage_key, multiplier in STAGE_SENSITIVITY.items():
        if stage_key in s or s in stage_key:
            return stage_key.title(), multiplier
    # Fallback to tillering if unrecognized
    return "Tillering (Default)", 0.75


def compute_weather_multiplier(
    disease_key: str,
    temp_c: Optional[float] = None,
    rh_pct: Optional[float] = None,
    rainfall_mm: Optional[float] = None
) -> Tuple[float, List[str]]:
    """
    Calculate environmental weather risk multiplier based on microclimate suitability.
    """
    profile = PATHOGEN_PROFILES[disease_key]
    fav_t_min, fav_t_max = profile["favorable_temp"]
    fav_rh_min, _ = profile["favorable_rh"]

    weather_multiplier = 1.00
    weather_triggers = []

    if temp_c is not None:
        if fav_t_min <= temp_c <= fav_t_max:
            weather_multiplier += 0.08
            weather_triggers.append(f"Temperature ({temp_c:.1f} deg C) within optimum pathogen virulence range [{fav_t_min}-{fav_t_max} deg C]")
        elif temp_c > 37.0 or temp_c < 16.0:
            weather_multiplier -= 0.10
            weather_triggers.append(f"Extreme temperature ({temp_c:.1f} deg C) naturally suppresses infection kinetics")

    if rh_pct is not None:
        if rh_pct >= fav_rh_min:
            weather_multiplier += 0.12
            weather_triggers.append(f"High Relative Humidity ({rh_pct:.1f}%) promotes active spore germination and droplet transmission")
        elif rh_pct < 65.0:
            weather_multiplier -= 0.08
            weather_triggers.append(f"Low Relative Humidity ({rh_pct:.1f}%) suppresses sporulation")

    if rainfall_mm is not None:
        if rainfall_mm > 15.0:
            weather_multiplier += 0.07
            weather_triggers.append(f"Recent rainfall ({rainfall_mm:.1f} mm) provides persistent leaf wetness required for penetration")

    weather_multiplier = float(np.clip(weather_multiplier, 0.80, 1.25))
    return weather_multiplier, weather_triggers


def classify_risk_tier(expected_loss: float) -> str:
    """Classify expected yield loss into standard agricultural risk action tiers."""
    if expected_loss < 10.0:
        return "Low Risk"
    elif expected_loss < 25.0:
        return "Moderate Risk"
    elif expected_loss < 45.0:
        return "High Risk"
    else:
        return "Critical Risk (Severe Emergency)"


def predict_yield_loss(
    disease_name: str,
    severity_input: Union[float, int],
    crop_stage: str,
    temperature_c: Optional[float] = None,
    relative_humidity_pct: Optional[float] = None,
    rainfall_mm: Optional[float] = None
) -> Dict[str, Union[str, float, int, List[str], Dict]]:
    """
    Predict agronomic rice crop yield loss and generate ICAR-compliant management advisories.

    Args:
        disease_name: Detected disease (e.g., 'Blast', 'Bacterial Leaf Blight', 'Brown Spot', 'Sheath Blight').
        severity_input: Either severity percentage (0.0 to 100.0) or IRRI SES Grade (0, 1, 3, 5, 7, 9).
        crop_stage: Crop growth stage (e.g., 'Tillering', 'Panicle Initiation', 'Flowering', 'Grain Filling').
        temperature_c: Optional ambient temperature in °C.
        relative_humidity_pct: Optional relative humidity percentage.
        rainfall_mm: Optional 24-48h rainfall accumulation in mm.

    Returns:
        Structured prediction report containing:
            - disease_name: Standardized disease designation
            - crop_growth_stage: Identified phenological stage
            - stage_sensitivity_multiplier: Numerical sensitivity factor
            - estimated_loss_range_pct: (min_loss, max_loss)
            - expected_loss_pct: Expected mean yield reduction %
            - risk_classification: Risk tier (Low, Moderate, High, Critical)
            - weather_risk_multiplier: Applied environmental factor
            - weather_diagnostic_notes: List of active meteorological triggers
            - management_advisory: ICAR chemical & cultural recommendations
    """
    d_key = normalize_disease_key(disease_name)
    pathogen = PATHOGEN_PROFILES[d_key]

    # Resolve severity input (if given as IRRI grade integer, convert to median grade percentage)
    if isinstance(severity_input, int) and severity_input in [0, 1, 3, 5, 7, 9]:
        grade = severity_input
        grade_medians = {0: 0.0, 1: 5.0, 3: 17.5, 5: 37.5, 7: 62.5, 9: 87.5}
        severity_pct = grade_medians[grade]
        _, category, desc = map_percentage_to_grade(severity_pct)
    else:
        severity_pct = float(max(0.0, min(100.0, severity_input)))
        grade, category, desc = map_percentage_to_grade(severity_pct)

    stage_name, stage_multiplier = normalize_growth_stage(crop_stage)
    weather_multiplier, weather_triggers = compute_weather_multiplier(
        disease_key=d_key,
        temp_c=temperature_c,
        rh_pct=relative_humidity_pct,
        rainfall_mm=rainfall_mm
    )

    # Nonlinear Yield Loss Function:
    # Loss = Max_Loss * (1 - exp(- (Damage_Slope * Severity / 100) * Stage_Multiplier * Weather_Multiplier))
    base_exponent = (pathogen["damage_slope"] * (severity_pct / 100.0)) * stage_multiplier * weather_multiplier
    raw_loss = pathogen["max_possible_loss"] * (1.0 - np.exp(-1.45 * base_exponent))

    expected_loss = float(np.clip(raw_loss, 0.0, pathogen["max_possible_loss"]))

    # Confidence uncertainty band (+/- 15% to 20%)
    min_loss = float(np.clip(expected_loss * 0.82, 0.0, pathogen["max_possible_loss"]))
    max_loss = float(np.clip(expected_loss * 1.20, min_loss, pathogen["max_possible_loss"]))

    risk_tier = classify_risk_tier(expected_loss)

    return {
        "disease_detected": pathogen["common_name"],
        "growth_stage": stage_name,
        "stage_sensitivity_factor": stage_multiplier,
        "severity_percentage": round(severity_pct, 2),
        "severity_grade": grade,
        "severity_category": category,
        "expected_yield_loss_pct": round(expected_loss, 1),
        "yield_loss_range_pct": (round(min_loss, 1), round(max_loss, 1)),
        "risk_classification": risk_tier,
        "weather_risk_multiplier": round(weather_multiplier, 2),
        "weather_diagnostic_notes": weather_triggers,
        "icar_management_advisory": pathogen["advisory"]
    }


# =====================================================================
# 3. Standalone Verification & Demonstration Block
# =====================================================================

def create_synthetic_leaf(severity_type: str = "moderate") -> Tuple[np.ndarray, np.ndarray]:
    """Generate sample leaf image and corresponding CAM heatmap for testing."""
    h, w = 250, 250
    img = np.full((h, w, 3), (210, 230, 205), dtype=np.uint8)

    # Leaf blade contour
    blade_pts = np.array([[20, 230], [100, 130], [220, 20], [210, 35], [130, 160], [35, 240]], dtype=np.int32)
    cv2.fillPoly(img, [blade_pts], (40, 135, 45))

    # Midrib vein
    cv2.line(img, (25, 235), (215, 25), (65, 165, 70), 2)

    # Synthetic CAM Gaussian map
    cam = np.zeros((h, w), dtype=np.float32)

    if severity_type == "mild":
        # Small isolated lesion
        cv2.ellipse(img, (120, 145), (10, 5), 45, 0, 360, (30, 60, 130), -1)
        cv2.circle(cam, (120, 145), 25, 1.0, -1)
    elif severity_type == "moderate":
        # Multiple coalescing spots
        cv2.ellipse(img, (110, 150), (16, 7), 45, 0, 360, (25, 55, 120), -1)
        cv2.ellipse(img, (150, 105), (14, 6), 40, 0, 360, (25, 55, 120), -1)
        cv2.circle(cam, (110, 150), 32, 1.0, -1)
        cv2.circle(cam, (150, 105), 28, 0.9, -1)
    else:  # severe
        # Large blighted area
        cv2.ellipse(img, (100, 160), (28, 12), 45, 0, 360, (20, 50, 110), -1)
        cv2.ellipse(img, (140, 115), (25, 10), 40, 0, 360, (20, 50, 110), -1)
        cv2.ellipse(img, (175, 75), (22, 9), 40, 0, 360, (20, 50, 110), -1)
        cv2.circle(cam, (100, 160), 45, 1.0, -1)
        cv2.circle(cam, (140, 115), 42, 1.0, -1)
        cv2.circle(cam, (175, 75), 38, 0.95, -1)

    cam = cv2.GaussianBlur(cam, (25, 25), 0)
    if np.max(cam) > 0:
        cam /= np.max(cam)

    return img, cam


def main():
    print("=" * 80)
    print(" RICE DISEASE SEVERITY ENGINE & AGRONOMIC YIELD PREDICTOR (ICAR/IRRI)")
    print("=" * 80)

    # -------------------------------------------------------------
    # DEMO 1: Image & CAM-guided Severity Estimation
    # -------------------------------------------------------------
    print("\n--- 1. IMAGE-BASED & CAM-GUIDED SEVERITY CALCULATOR TESTS ---")
    test_cases = [("mild", "Mild Case"), ("moderate", "Moderate Case"), ("severe", "Severe Case")]

    for case_key, label in test_cases:
        img_sample, cam_sample = create_synthetic_leaf(case_key)
        result = calculate_severity_score(img_sample, cam_heatmap=cam_sample)

        print(f"\n[{label}] ({result['estimation_mode']})")
        print(f"  Affected Leaf Area : {result['affected_percentage']:.2f}%")
        print(f"  IRRI / ICAR Grade  : Grade {result['severity_grade']} ({result['severity_category']})")
        print(f"  Description        : {result['grade_description']}")
        print(f"  Pixel Counts       : {result['lesion_pixels']} lesion px / {result['total_leaf_pixels']} leaf px")

    # -------------------------------------------------------------
    # DEMO 2: Agronomic Yield Loss Predictions
    # -------------------------------------------------------------
    print("\n\n" + "=" * 80)
    print("--- 2. AGRONOMIC YIELD LOSS PREDICTION & ICAR ADVISORY BENCHMARKS ---")
    print("=" * 80)

    scenarios = [
        {
            "scenario": "Scenario A: Catastrophic Neck/Foliar Blast at Panicle Initiation",
            "disease": "Blast",
            "severity": 32.0,  # High (Grade 5)
            "stage": "Panicle Initiation",
            "weather": {"temperature_c": 24.5, "relative_humidity_pct": 92.0, "rainfall_mm": 25.0}
        },
        {
            "scenario": "Scenario B: Bacterial Leaf Blight at Early Tillering with Weather Suppression",
            "disease": "Bacterial Leaf Blight",
            "severity": 18.0,  # Moderate (Grade 3)
            "stage": "Tillering",
            "weather": {"temperature_c": 38.0, "relative_humidity_pct": 58.0, "rainfall_mm": 0.0}
        },
        {
            "scenario": "Scenario C: Brown Spot at Flowering under Humid Conditions",
            "disease": "Brown Spot",
            "severity": 22.0,  # Moderate (Grade 3)
            "stage": "Flowering",
            "weather": {"temperature_c": 28.0, "relative_humidity_pct": 88.0, "rainfall_mm": 12.0}
        },
        {
            "scenario": "Scenario D: Sheath Blight at Late Dough / Maturity Stage",
            "disease": "Sheath Blight",
            "severity": 45.0,  # High (Grade 5)
            "stage": "Dough / Maturity",
            "weather": {"temperature_c": 30.0, "relative_humidity_pct": 82.0, "rainfall_mm": 5.0}
        }
    ]

    for sc in scenarios:
        w = sc["weather"]
        pred = predict_yield_loss(
            disease_name=sc["disease"],
            severity_input=sc["severity"],
            crop_stage=sc["stage"],
            temperature_c=w["temperature_c"],
            relative_humidity_pct=w["relative_humidity_pct"],
            rainfall_mm=w["rainfall_mm"]
        )

        print(f"\n{sc['scenario']}")
        print(f"  Pathogen Profile        : {pred['disease_detected']}")
        print(f"  Crop Growth Stage       : {pred['growth_stage']} (Sensitivity Multiplier: {pred['stage_sensitivity_factor']}x)")
        print(f"  Severity Assessment     : {pred['severity_percentage']}% (IRRI Grade {pred['severity_grade']} - {pred['severity_category']})")
        print(f"  Environmental Multiplier: {pred['weather_risk_multiplier']}x")
        if pred["weather_diagnostic_notes"]:
            for note in pred["weather_diagnostic_notes"]:
                print(f"    * {note}")
        print(f"  >> EXPECTED YIELD LOSS  : {pred['expected_yield_loss_pct']}%  [Range: {pred['yield_loss_range_pct'][0]}% - {pred['yield_loss_range_pct'][1]}%]")
        print(f"  >> RISK CLASSIFICATION  : {pred['risk_classification']}")
        print(f"  >> ICAR CHEMICAL ACTION : {pred['icar_management_advisory']['chemical']}")
        print(f"  >> CULTURAL ADVISORY    : {pred['icar_management_advisory']['cultural']}")

    print("\n" + "=" * 80)
    print(" ALL BENCHMARKS COMPLETED SUCCESSFULLY.")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
