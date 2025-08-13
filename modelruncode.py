# -*- coding: utf-8 -*-
"""
Enhanced Grapevine Leaf Health Analyzer with Environmental Recommendations
Version 2.1 (Added Bounding Box and Label Drawing)

This script enhances the original leaf classifier with:
1. Environmental data integration
2. Cause analysis engine
3. Recommendation generation
4. Comprehensive reporting system
5. Visual output with bounding boxes and health labels
"""

import cv2
from ultralytics import YOLO
import os
import numpy as np
import pandas as pd
import time
import json
import matplotlib.pyplot as plt
from datetime import datetime
# Removed unused sklearn imports for this specific modification
# from sklearn.ensemble import RandomForestClassifier
# import pickle

# --- Configuration ---
model_path = 'runs/detect/train2/weights/best.pt'
image_path = 'test2.jpg' # Changed to test6 as per previous request reference
confidence_threshold = 0.10
output_csv_file = 'leaf_features_output.csv' # For feature data
output_image_file = 'predicted_output.jpg'   # For the image with boxes/labels

# New configuration paths
env_data_path = 'environmental_data.json'
recommendation_output = 'vineyard_recommendations.json'
report_image_file = 'vineyard_report.jpg' # For the matplotlib report

# --- Color Mapping for Bounding Boxes and Labels (BGR Format) ---
LABEL_COLORS = {
    "Healthy": (0, 255, 0),        # Green
    "Chlorotic": (0, 255, 255),    # Yellow
    "Pale/Stressed": (0, 165, 255),# Orange
    "Indeterminate": (128, 128, 128) # Gray
}
TEXT_COLOR = (255, 255, 255) # White text for contrast on colored background

# --- Environmental Data Structure ---
# Define optimal ranges for different parameters
# ...(rest of the function definitions remain the same)...
# --- Environmental Data Structure ---
# Define optimal ranges for different parameters
optimal_ranges = {
    'nitrogen_ppm': (30, 50),         # Optimal nitrogen range in ppm
    'phosphorus_ppm': (20, 40),       # Optimal phosphorus range in ppm
    'potassium_ppm': (150, 250),      # Optimal potassium range in ppm
    'soil_moisture': (0.25, 0.4),     # Optimal soil moisture content (fraction)
    'soil_ph': (5.5, 6.5),            # Optimal pH for grapevines
    'temperature_c': (15, 30),        # Optimal temperature range in Celsius
    'light_intensity_lux': (30000, 80000),  # Optimal light intensity in lux
    'humidity_pct': (60, 80)          # Optimal humidity percentage
}

# Sample environmental data reader (replace with your actual sensor data integration)
def read_environmental_data(env_data_path):
    """
    Reads environmental data from sensors or a JSON file.
    In a production environment, this would connect to actual sensors.
    """
    print("\n--- Reading Environmental Data ---")

    try:
        # Check if environmental data file exists
        if os.path.exists(env_data_path):
            with open(env_data_path, 'r') as f:
                env_data = json.load(f)
                print(f"Successfully loaded environmental data from {env_data_path}")

                # Check if this is the new nested format or old flat format
                if 'readings' in env_data and 'optimal_ranges_maharashtra' in env_data:
                    print("Detected nested JSON format with specific optimal ranges")
                    # Use the ranges from the file if available
                    loaded_optimal_ranges = env_data.get('optimal_ranges_maharashtra', {})
                else:
                    print("Using default optimal ranges or flat JSON format")
                    loaded_optimal_ranges = optimal_ranges # Fallback to default

                # Print current environmental readings
                print("\nCurrent Environmental Readings:")

                # For nested format
                if 'readings' in env_data:
                    soil_params = env_data['readings'].get('soil_parameters', {})
                    weather_params = env_data['readings'].get('weather_parameters', {})
                    all_params = {**soil_params, **weather_params}

                    for key, value in all_params.items():
                         if key in loaded_optimal_ranges:
                            optimal = loaded_optimal_ranges[key]
                            status = "OPTIMAL"
                            # Ensure optimal is a list/tuple with two elements
                            if isinstance(optimal, (list, tuple)) and len(optimal) == 2:
                                if value < optimal[0]:
                                    status = "LOW"
                                elif value > optimal[1]:
                                    status = "HIGH"
                                print(f"  - {key}: {value} (Status: {status}, Optimal Range: {optimal})")
                            else:
                                print(f"  - {key}: {value} (Optimal Range definition issue: {optimal})")
                         else:
                             print(f"  - {key}: {value} (No optimal range defined)")


                # For flat format (legacy support)
                elif not 'readings' in env_data:
                    for key, value in env_data.items():
                        if key != 'timestamp':
                            optimal = loaded_optimal_ranges.get(key, ("Unknown", "Unknown"))
                            status = "OPTIMAL"
                            if optimal[0] != "Unknown":
                                if value < optimal[0]:
                                    status = "LOW"
                                elif value > optimal[1]:
                                    status = "HIGH"
                            print(f"  - {key}: {value} (Status: {status}, Optimal Range: {optimal})")

        else:
            # Generate sample data for demonstration with the new nested structure
            print(f"Environmental data file not found at {env_data_path}. Creating sample data.")
            env_data = {
                "timestamp": datetime.now().isoformat(),
                "location": "Nashik, Maharashtra, India",
                "readings": {
                    "soil_parameters": {
                        "nitrogen_ppm": 18.5,
                        "phosphorus_ppm": 22.4,
                        "potassium_ppm": 175.8,
                        "soil_moisture": 0.21,
                        "soil_ph": 7.8
                    },
                    "weather_parameters": {
                        "temperature_c": 32.5,
                        "humidity_pct": 43.2,
                        "light_intensity_lux": 86500
                    }
                },
                "optimal_ranges_maharashtra": {
                    "nitrogen_ppm": [25, 45],
                    "phosphorus_ppm": [20, 40],
                    "potassium_ppm": [150, 250],
                    "soil_moisture": [0.25, 0.35],
                    "soil_ph": [6.0, 7.2],
                    "temperature_c": [25, 35],
                    "humidity_pct": [50, 75],
                    "light_intensity_lux": [40000, 80000]
                }
            }

            # Save sample data for future use
            with open(env_data_path, 'w') as f:
                json.dump(env_data, f, indent=4)
                print(f"Sample environmental data saved to {env_data_path}")

        return env_data

    except Exception as e:
        print(f"Error reading environmental data: {e}")
        # Return a default structure or None to prevent downstream errors
        return { "readings": {}, "optimal_ranges_maharashtra": optimal_ranges }


# --- Cause Analysis Engine ---
def analyze_causes(leaf_features, env_data):
    """
    Analyzes leaf health issues and links them to environmental factors.
    Returns possible causes with confidence levels.
    """
    print("\n--- Analyzing Potential Causes ---")

    # Ensure data is present
    if not leaf_features:
        print("No leaf features detected. Cannot analyze causes.")
        return []
    if not env_data or 'readings' not in env_data or 'optimal_ranges_maharashtra' not in env_data:
        print("Missing or incomplete environmental data. Cannot analyze causes.")
        return []

    # Extract parameters and optimal ranges safely
    soil_params = env_data.get('readings', {}).get('soil_parameters', {})
    weather_params = env_data.get('readings', {}).get('weather_parameters', {})
    optimal_ranges = env_data.get('optimal_ranges_maharashtra', {})

    # Group leaf health classifications
    health_counts = {}
    for feat in leaf_features:
        label = feat.get('health_label', 'Unknown') # Use .get for safety
        health_counts[label] = health_counts.get(label, 0) + 1

    total_leaves = len(leaf_features)
    if total_leaves == 0:
        print("No leaves found in features.")
        return []

    print(f"Health distribution among {total_leaves} leaves:")
    for label, count in health_counts.items():
        print(f"  - {label}: {count} leaves ({count/total_leaves*100:.1f}%)")

    causes = []
    pale_percent = health_counts.get('Pale/Stressed', 0) / total_leaves * 100
    chlorotic_percent = health_counts.get('Chlorotic', 0) / total_leaves * 100

    # --- Rule checks ---
    # Rule 1: Low nitrogen -> Pale/Stressed
    if 'nitrogen_ppm' in soil_params and 'nitrogen_ppm' in optimal_ranges:
        nitrogen_ppm = soil_params['nitrogen_ppm']
        nitrogen_optimal = optimal_ranges['nitrogen_ppm']
        if isinstance(nitrogen_optimal, list) and len(nitrogen_optimal) == 2 and nitrogen_ppm < nitrogen_optimal[0]:
             # Scale confidence based on how low the value is
            deficit = nitrogen_optimal[0] - nitrogen_ppm
            base_confidence = 40 # Minimum confidence if below threshold
            scale_factor = 3 # How much confidence increases per unit deficit
            confidence = min(95, base_confidence + deficit * scale_factor) # Cap at 95%
            if pale_percent > 10: # Only suggest if significant percentage affected
                causes.append({
                    'issue': 'Pale/Stressed Leaves',
                    'cause': 'Nitrogen Deficiency',
                    'confidence': confidence,
                    'current_value': nitrogen_ppm,
                    'optimal_range': nitrogen_optimal,
                    'affected_percent': pale_percent
                })

    # Rule 2: Low soil moisture -> Pale/Stressed
    if 'soil_moisture' in soil_params and 'soil_moisture' in optimal_ranges:
        soil_moisture = soil_params['soil_moisture']
        moisture_optimal = optimal_ranges['soil_moisture']
        if isinstance(moisture_optimal, list) and len(moisture_optimal) == 2 and soil_moisture < moisture_optimal[0]:
            deficit = moisture_optimal[0] - soil_moisture
            confidence = min(95, 50 + deficit * 150) # Confidence increases sharply with dryness
            if pale_percent > 15: # Higher threshold for water stress link
                causes.append({
                    'issue': 'Pale/Stressed Leaves',
                    'cause': 'Water Stress (Low Soil Moisture)',
                    'confidence': confidence,
                    'current_value': soil_moisture,
                    'optimal_range': moisture_optimal,
                    'affected_percent': pale_percent
                })

    # Rule 3: High pH -> Chlorotic (Iron Lockout)
    if 'soil_ph' in soil_params and 'soil_ph' in optimal_ranges:
        soil_ph = soil_params['soil_ph']
        ph_optimal = optimal_ranges['soil_ph']
        # Check if pH is significantly above the optimal *upper* bound
        if isinstance(ph_optimal, list) and len(ph_optimal) == 2 and soil_ph > ph_optimal[1] + 0.3: # e.g., > 7.5 if max is 7.2
            excess = soil_ph - ph_optimal[1]
            confidence = min(90, 50 + excess * 25) # Confidence increases with pH deviation
            if chlorotic_percent > 10:
                causes.append({
                    'issue': 'Chlorotic Leaves',
                    'cause': 'Potential Iron/Micronutrient Deficiency (High pH Lockout)',
                    'confidence': confidence,
                    'current_value': soil_ph,
                    'optimal_range': ph_optimal,
                    'affected_percent': chlorotic_percent
                })

    # Rule 4: Low phosphorus -> Chlorotic (Less common, lower confidence)
    if 'phosphorus_ppm' in soil_params and 'phosphorus_ppm' in optimal_ranges:
        phosphorus_ppm = soil_params['phosphorus_ppm']
        phosphorus_optimal = optimal_ranges['phosphorus_ppm']
        if isinstance(phosphorus_optimal, list) and len(phosphorus_optimal) == 2 and phosphorus_ppm < phosphorus_optimal[0] - 5: # Significantly low
            deficit = phosphorus_optimal[0] - phosphorus_ppm
            confidence = min(75, 30 + deficit * 2.5) # Lower base confidence and scaling for P
            if chlorotic_percent > 10:
                 causes.append({
                    'issue': 'Chlorotic Leaves',
                    'cause': 'Phosphorus Deficiency',
                    'confidence': confidence,
                    'current_value': phosphorus_ppm,
                    'optimal_range': phosphorus_optimal,
                    'affected_percent': chlorotic_percent
                })

    # Rule 5: Extreme Temperature -> General Stress (Pale/Stressed)
    if 'temperature_c' in weather_params and 'temperature_c' in optimal_ranges:
        temp_c = weather_params['temperature_c']
        temp_optimal = optimal_ranges['temperature_c']
        if isinstance(temp_optimal, list) and len(temp_optimal) == 2:
            if temp_c < temp_optimal[0] - 5 or temp_c > temp_optimal[1] + 5: # Significantly outside range
                 deviation = max(temp_optimal[0] - temp_c, temp_c - temp_optimal[1])
                 confidence = min(85, 45 + deviation * 3)
                 stress_type = "Cold Stress" if temp_c < temp_optimal[0] else "Heat Stress"
                 if pale_percent > 10:
                    causes.append({
                        'issue': 'Pale/Stressed Leaves',
                        'cause': f'{stress_type}',
                        'confidence': confidence,
                        'current_value': temp_c,
                        'optimal_range': temp_optimal,
                        'affected_percent': pale_percent
                    })

    # Rule 6: Extreme Light -> Potential Bleaching/Stress (Pale/Stressed)
    if 'light_intensity_lux' in weather_params and 'light_intensity_lux' in optimal_ranges:
        light_lux = weather_params['light_intensity_lux']
        light_optimal = optimal_ranges['light_intensity_lux']
        if isinstance(light_optimal, list) and len(light_optimal) == 2:
            if light_lux > light_optimal[1] + 10000: # Significantly high light
                 excess = light_lux - light_optimal[1]
                 confidence = min(80, 40 + excess / 1000) # Confidence increases with excess light
                 if pale_percent > 10:
                     causes.append({
                        'issue': 'Pale/Stressed Leaves',
                        'cause': 'Potential Light Stress (Excessive Light)',
                        'confidence': confidence,
                        'current_value': light_lux,
                        'optimal_range': light_optimal,
                        'affected_percent': pale_percent
                    })


    # Sort causes by confidence (highest first)
    causes = sorted(causes, key=lambda x: x['confidence'], reverse=True)

    # Print analysis results
    if causes:
        print("\nPossible causes identified:")
        for i, cause in enumerate(causes):
            print(f"  {i+1}. {cause['cause']} - {cause['confidence']:.1f}% confidence")
            print(f"     Related to {cause['issue']} affecting {cause['affected_percent']:.1f}% of leaves")
            # Check if cause split is valid before accessing index
            cause_key_parts = cause['cause'].split()
            value_key_guess = cause_key_parts[0].lower() + "_ppm" if 'Deficiency' in cause['cause'] else cause_key_parts[0].lower()
            if 'high ph' in cause['cause'].lower(): value_key_guess = 'soil_ph'
            if 'water stress' in cause['cause'].lower(): value_key_guess = 'soil_moisture'
            if 'stress' in cause['cause'].lower() and 'light' in cause['cause'].lower(): value_key_guess = 'light_intensity_lux'
            if 'stress' in cause['cause'].lower() and ('heat' in cause['cause'].lower() or 'cold' in cause['cause'].lower()): value_key_guess = 'temperature_c'


            print(f"     Current Value: {cause['current_value']} (Optimal: {cause['optimal_range']})")
    else:
        # If no specific causes, check overall health
        healthy_percent = health_counts.get('Healthy', 0) / total_leaves * 100
        if healthy_percent > 75:
            print("Vineyard appears mostly healthy based on leaf analysis. Monitor environmental conditions.")
        else:
            print("No clear single environmental cause identified, but overall health may be suboptimal.")
            print("Consider broader soil tests or tissue analysis for hidden deficiencies.")

    return causes

# --- Recommendation Engine ---
def generate_recommendations(causes, env_data):
    """
    Generates specific, actionable recommendations based on identified causes.
    Focuses on practical advice relevant to Maharashtra conditions.
    """
    print("\n--- Generating Recommendations ---")

    if not causes:
        print("No recommendations needed - no high-confidence causes identified.")
        return []
    if not env_data or 'readings' not in env_data or 'optimal_ranges_maharashtra' not in env_data:
        print("Missing or incomplete environmental data. Cannot generate recommendations.")
        return []

    soil_params = env_data.get('readings', {}).get('soil_parameters', {})
    weather_params = env_data.get('readings', {}).get('weather_parameters', {})
    optimal_ranges = env_data.get('optimal_ranges_maharashtra', {})

    recommendations = []
    applied_actions = set() # To avoid duplicate core actions (e.g., multiple reasons to adjust pH)

    for cause in causes:
        # Only generate recommendations for causes with > 50% confidence
        if cause['confidence'] < 50:
            continue

        rec = {
            'issue': cause['issue'],
            'cause': cause['cause'],
            'confidence': cause['confidence'],
            'current_value': cause['current_value'],
            'optimal_range': cause['optimal_range'],
            'recommendations': []
        }
        action_key = "" # Key to track the core action type

        # --- Nitrogen Deficiency ---
        if 'Nitrogen Deficiency' in cause['cause'] and 'nitrogen' not in applied_actions:
            action_key = 'nitrogen'
            current_n = cause['current_value']
            target_n = optimal_ranges.get('nitrogen_ppm', [25, 45])[0] # Target lower end of optimal
            deficit_n = max(0, target_n - current_n)

            if deficit_n > 3: # Only recommend if deficit is significant
                # Simple estimation: 1 ppm deficit might need ~2-3 kg N/hectare
                required_n_kg_ha = round(deficit_n * 2.5, 1)

                rec['recommendations'].append({
                    'action': 'Apply Nitrogen Source',
                    'details': f'Apply approx. {required_n_kg_ha} kg/ha of actual Nitrogen. Choose source based on soil type and pH.',
                    'method': 'Split application: 50% Urea/Ammonium Sulphate via soil, 50% via fertigation or foliar spray (e.g., Urea 1-2%) for quicker green-up.',
                    'timing': 'Apply soil portion soon. Foliar spray can be applied immediately during cooler parts of the day.',
                    'caution': 'Avoid excessive N, especially later in season (can delay fruit ripening). Re-test soil in 3-4 weeks.',
                    'priority': 'High'
                })

        # --- Water Stress (Low Moisture) ---
        elif 'Water Stress' in cause['cause'] and 'irrigation' not in applied_actions:
             action_key = 'irrigation'
             current_moisture = cause['current_value']
             target_moisture = optimal_ranges.get('soil_moisture', [0.25, 0.35])[0] # Target lower end

             # Estimate irrigation need (very rough - depends heavily on soil type, ET)
             # Assume 1% moisture deficit in top 30cm needs ~3mm water
             deficit_pct = (target_moisture - current_moisture) * 100
             water_needed_mm = round(deficit_pct * 3, 1) if deficit_pct > 2 else 0

             if water_needed_mm > 5: # Only recommend if significant water needed
                rec['recommendations'].append({
                    'action': 'Adjust Irrigation Schedule',
                    'details': f'Increase irrigation frequency or duration to raise soil moisture. Aim to apply approx. {water_needed_mm} mm equivalent water.',
                    'method': 'Use drip irrigation efficiently. Check emitter flow rates and distribution uniformity.',
                    'timing': 'Apply irrigation ASAP, preferably early morning or late evening to reduce evaporation.',
                    'caution': 'Monitor runoff. Ensure drainage is adequate. Check moisture levels again in 2-3 days using a soil probe or sensor.',
                    'priority': 'Critical'
                })

        # --- High pH (Iron/Micronutrient Lockout) ---
        elif 'High pH Lockout' in cause['cause'] and 'ph_adjust' not in applied_actions:
            action_key = 'ph_adjust'
            current_ph = cause['current_value']

            rec['recommendations'].append({
                'action': 'Address High Soil pH & Micronutrient Availability',
                'details': f'Current pH ({current_ph}) is high, likely reducing micronutrient (esp. Iron) uptake.',
                'method': [
                    'Short-term: Apply chelated Iron (Fe-EDDHA recommended for high pH) via fertigation or foliar spray.',
                    'Long-term: Gradually lower pH using soil acidifiers like elemental sulfur (requires microbial action, slow) or incorporate acidic organic matter (compost). Amount depends on soil buffering capacity - consult local expert.',
                    'Consider tissue analysis to confirm specific micronutrient deficiencies.'
                ],
                'timing': 'Apply foliar spray immediately for quick relief. Begin long-term soil treatment plan.',
                'caution': 'Sulfur application needs careful calculation. Over-acidification can harm roots. Chelated forms are more effective but costlier.',
                'priority': 'High'
            })

        # --- Phosphorus Deficiency ---
        elif 'Phosphorus Deficiency' in cause['cause'] and 'phosphorus' not in applied_actions:
             action_key = 'phosphorus'
             current_p = cause['current_value']
             target_p = optimal_ranges.get('phosphorus_ppm', [20, 40])[0]
             deficit_p = max(0, target_p - current_p)

             if deficit_p > 5: # Significant P deficit
                # Rough estimate: 1 ppm deficit might need ~4-5 kg P2O5/hectare
                required_p_kg_ha = round(deficit_p * 4.5, 1)

                rec['recommendations'].append({
                    'action': 'Apply Phosphorus Source',
                    'details': f'Apply approx. {required_p_kg_ha} kg/ha of P2O5. Use sources like Single Super Phosphate (SSP) or DAP.',
                    'method': 'Incorporate into the soil before planting or apply banded near the root zone as P is immobile. Fertigation with MAP/MKP is possible.',
                    'timing': 'Best applied pre-season or early in growth. Foliar P is generally less effective for major deficits.',
                    'caution': 'Ensure pH is adequate for P availability. Avoid excessive P which can interfere with Zinc uptake.',
                    'priority': 'Medium'
                })

        # --- Heat Stress ---
        elif 'Heat Stress' in cause['cause'] and 'heat_mitigation' not in applied_actions:
            action_key = 'heat_mitigation'
            rec['recommendations'].append({
                'action': 'Mitigate Heat Stress',
                'details': f'Temperatures ({cause["current_value"]}°C) are exceeding the optimal range ({cause["optimal_range"]}°C).',
                'method': [
                    'Ensure adequate irrigation to support transpirational cooling.',
                    'Consider applying kaolin clay-based particle films as sunscreen for leaves and fruit.',
                    'Evaluate use of shade nets (e.g., 30-40%) during peak heat periods, if economically viable.',
                    'Maintain healthy canopy for self-shading.'
                ],
                'timing': 'Implement measures during forecasted heatwaves or sustained high temperatures.',
                'caution': 'Shade nets reduce light; balance heat protection with photosynthetic needs.',
                'priority': 'Medium to High (depending on severity/duration)'
            })

        # --- Light Stress (Excessive Light) ---
        elif 'Light Stress' in cause['cause'] and 'light_mitigation' not in applied_actions:
             action_key = 'light_mitigation'
             rec['recommendations'].append({
                'action': 'Manage Excessive Light Exposure',
                'details': f'Light intensity ({cause["current_value"]} lux) is very high, potentially causing photoinhibition or bleaching.',
                'method': [
                    'Ensure adequate water and nutrients (esp. N, Mg) to support photosynthesis under high light.',
                    'Optimize canopy management for some leaf layering and self-shading.',
                    'Consider light-reducing measures like shade nets or particle films if stress symptoms (bleaching, scorching) are visible and persistent.'
                 ],
                'timing': 'Monitor leaf condition closely during peak sunlight hours.',
                'caution': 'Reducing light can impact yield; use only if clear signs of damage occur.',
                'priority': 'Low to Medium'
            })


        # Add the recommendation if it has actions and the action type hasn't been added yet
        if rec['recommendations'] and action_key and action_key not in applied_actions:
            recommendations.append(rec)
            applied_actions.add(action_key) # Mark this action type as added

    # Sort final recommendations by priority (Critical > High > Medium > Low)
    priority_map = {'Critical': 4, 'High': 3, 'Medium': 2, 'Low': 1}
    recommendations = sorted(recommendations, key=lambda r: priority_map.get(r['recommendations'][0].get('priority', 'Low'), 0), reverse=True)


    # Print generated recommendations
    if recommendations:
        print("\nGenerated Recommendations (Prioritized):")
        for i, rec in enumerate(recommendations):
            print(f"  {i+1}. Regarding {rec['issue']} (Cause: {rec['cause']}, {rec['confidence']:.1f}%):")
            for action in rec['recommendations']:
                print(f"     - Action: {action['action']} (Priority: {action.get('priority', 'N/A')})")
                if isinstance(action['details'], list):
                     for detail in action['details']: print(f"       - {detail}")
                else:
                     print(f"       - Details: {action['details']}")
                if 'method' in action:
                    if isinstance(action['method'], list):
                        print("       - Methods:")
                        for meth in action['method']: print(f"         * {meth}")
                    else:
                        print(f"       - Method: {action['method']}")
                if 'timing' in action: print(f"       - Timing: {action['timing']}")
                if 'caution' in action: print(f"       - Caution: {action['caution']}")

    return recommendations


# --- Save Results to JSON ---
def save_recommendations(recommendations, output_file):
    """Saves the recommendations to a JSON file with timestamp."""
    if not recommendations:
        print(f"No recommendations to save to {output_file}")
        return

    output_data = {
        'timestamp': datetime.now().isoformat(),
        'image_analyzed': os.path.basename(image_path),
        'recommendations': recommendations
    }

    try:
        with open(output_file, 'w') as f:
            json.dump(output_data, f, indent=4)
        print(f"\nRecommendations successfully saved to {output_file}")
    except Exception as e:
        print(f"Error saving recommendations: {e}")


# --- Create Visual Report ---
def create_visual_report(leaf_features, env_data, causes, recommendations, output_file="vineyard_report.jpg"):
    fig, axs = plt.subplots(2, 2, figsize=(15, 12))
    ax1 = axs[0, 0]
    ax2 = axs[0, 1]
    ax3 = axs[1, 0]
    

    ax1.set_title('Leaf Health Distribution', fontsize=18, color='blue')
    ax2.set_xlabel('Status vs Optimal', fontsize=14, color='purple')
    ax3.text(0.05, 0.95, cause_text, fontsize=12, color='red')
    fig.suptitle('Vineyard Health Dashboard', fontsize=24, color='darkcyan')

    """
    Creates a comprehensive visual report combining:
    1. Leaf health distribution pie chart
    2. Environmental readings bar chart relative to optimal ranges
    3. Top identified causes text
    4. Top recommended actions text
    """
    print("\n--- Creating Visual Report ---")

    if not leaf_features:
        print("Insufficient leaf data for visual report.")
        return
    if not env_data or 'readings' not in env_data or 'optimal_ranges_maharashtra' not in env_data:
        print("Insufficient environmental data for visual report.")
        # Optionally, create a report with only leaf data if desired
        # return

    # Safely extract data
    soil_params = env_data.get('readings', {}).get('soil_parameters', {})
    weather_params = env_data.get('readings', {}).get('weather_parameters', {})
    all_params = {**soil_params, **weather_params}
    optimal_ranges_report = env_data.get('optimal_ranges_maharashtra', {})


    try:
        fig, axs = plt.subplots(2, 2, figsize=(15, 12)) # Increased figure size
        fig.patch.set_facecolor('white') # White background

        # --- 1. Leaf Health Distribution Pie Chart ---
        ax1 = axs[0, 0]
        health_counts = {}
        for feat in leaf_features:
            label = feat.get('health_label', 'Unknown')
            health_counts[label] = health_counts.get(label, 0) + 1

        labels = list(health_counts.keys())
        sizes = list(health_counts.values())
        # Use defined colors, fallback to gray
        pie_colors = [LABEL_COLORS.get(label, (128, 128, 128)) for label in labels]
        # Convert BGR to RGB for matplotlib
        pie_colors_rgb = [(c[2]/255., c[1]/255., c[0]/255.) for c in pie_colors]

        if sizes:
            wedges, texts, autotexts = ax1.pie(sizes, labels=None, colors=pie_colors_rgb,
                                              autopct='%1.1f%%', startangle=140,
                                              wedgeprops=dict(width=0.4, edgecolor='w'))
            ax1.legend(wedges, labels, title="Health Status", loc="center left", bbox_to_anchor=(1, 0, 0.5, 1))
            plt.setp(autotexts, size=10, weight="bold", color="white")
            ax1.set_title('Leaf Health Distribution', fontsize=14)
        else:
            ax1.text(0.5, 0.5, 'No Leaves Detected', horizontalalignment='center', verticalalignment='center')
            ax1.set_title('Leaf Health Distribution', fontsize=14)
        ax1.axis('equal') # Equal aspect ratio ensures that pie is drawn as a circle.


        # --- 2. Environmental Conditions Bar Chart ---
        ax2 = axs[0, 1]
        env_params_names = []
        env_status_scores = [] # -1 (Low), 0 (Optimal), 1 (High)
        env_values_text = []

        # Define order for parameters
        param_order = [
            'soil_moisture', 'soil_ph', 'nitrogen_ppm', 'phosphorus_ppm', 'potassium_ppm',
            'temperature_c', 'humidity_pct', 'light_intensity_lux'
        ]

        for key in param_order:
             if key in all_params and key in optimal_ranges_report:
                value = all_params[key]
                optimal = optimal_ranges_report[key]
                param_name = key.replace('_ppm', '').replace('_pct', '%').replace('_c','°C').replace('_',' ').title()
                env_params_names.append(param_name)
                env_values_text.append(f"{value:.1f}") # Store value for annotation

                status_score = 0 # Optimal
                color = 'green'
                if isinstance(optimal, (list, tuple)) and len(optimal) == 2:
                     if value < optimal[0]:
                        status_score = -1 # Low
                        color = 'orange'
                     elif value > optimal[1]:
                        status_score = 1 # High
                        color = 'red'
                env_status_scores.append(status_score)


        if env_params_names:
            y_pos = np.arange(len(env_params_names))
            bars = ax2.barh(y_pos, env_status_scores, color=[{' -1':'orange', '0':'green', '1':'red'}.get(str(s), 'gray') for s in env_status_scores], height=0.6)
            ax2.set_yticks(y_pos)
            ax2.set_yticklabels(env_params_names, fontsize=10)
            ax2.set_xticks([-1, 0, 1])
            ax2.set_xticklabels(['Low', 'Optimal', 'High'])
            ax2.set_xlabel('Environmental Status vs Optimal Range', fontsize=12)
            ax2.set_title('Environmental Conditions Overview', fontsize=14)
            ax2.axvline(0, color='grey', linestyle='--', linewidth=0.7) # Line for optimal center
            ax2.set_xlim(-1.5, 1.5)

             # Add value labels to the bars
            for i, bar in enumerate(bars):
                 xval = bar.get_width()
                 yval = bar.get_y() + bar.get_height() / 2
                 label = env_values_text[i]
                 ha = 'left' if xval <= 0 else 'right'
                 va = 'center'
                 offset = 5 if xval <= 0 else -5
                 ax2.text(xval + (0.1 * np.sign(xval + 0.01)), yval, label, ha=ha, va=va, fontsize=9, color='black', bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.7))

        else:
             ax2.text(0.5, 0.5, 'No Environmental Data', horizontalalignment='center', verticalalignment='center')
             ax2.set_title('Environmental Conditions Overview', fontsize=14)


        # --- 3. Top Causes Text Box ---
        ax3 = axs[1, 0]
        ax3.axis('off')
        cause_text = "TOP IDENTIFIED CAUSES:\n" + ("-"*25) + "\n"
        if causes:
            for i, cause in enumerate(causes[:3]): # Display top 3 causes
                cause_text += f"{i+1}. {cause['cause']} ({cause['confidence']:.0f}% conf.)\n"
                cause_text += f"   - Issue: {cause['issue']} ({cause['affected_percent']:.0f}% leaves)\n"
                cause_text += f"   - Current: {cause['current_value']:.1f} (Optimal: {cause['optimal_range']})\n\n"
        else:
            cause_text += "No significant causes identified based on current data.\nVineyard conditions appear generally within acceptable ranges or issues are not clearly linked to measured parameters."

        ax3.text(0.05, 0.95, cause_text, fontsize=10, verticalalignment='top', wrap=True)
        ax3.set_title('Potential Issue Analysis', fontsize=14, loc='left')


        # --- 4. Top Recommendations Text Box ---
        ax4 = axs[1, 1]
        ax4.axis('off')
        rec_text = "PRIORITY ACTIONS:\n" + ("-"*20) + "\n"
        if recommendations:
             for i, rec in enumerate(recommendations[:3]): # Display top 3 recommendations
                 rec_text += f"{i+1}. For {rec['cause']}:\n"
                 action = rec['recommendations'][0] # Assuming first action is primary
                 rec_text += f"   - ACTION: {action['action']} (Priority: {action.get('priority', 'N/A')})\n"
                 # Add one key detail
                 if isinstance(action['details'], list):
                     rec_text += f"   - Detail: {action['details'][0]}\n\n"
                 else:
                      rec_text += f"   - Detail: {action['details'].split('.')[0]}\n\n" # First sentence
        else:
            rec_text += "No specific actions recommended at this time.\nContinue monitoring vineyard health and environmental conditions."

        ax4.text(0.05, 0.95, rec_text, fontsize=10, verticalalignment='top', wrap=True)
        ax4.set_title('Recommended Actions', fontsize=14, loc='left')

        # --- Overall Title and Footer ---
        fig.suptitle(f"Vineyard Health Dashboard - {os.path.basename(image_path)}", fontsize=18, weight='bold')
        plt.figtext(0.5, 0.01, f"Report Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                   ha='center', fontsize=9, color='gray')

        # Adjust layout tightly
        plt.tight_layout(rect=[0.02, 0.03, 0.98, 0.95]) # Adjust rect to prevent title overlap

        # Save the figure
        plt.savefig(output_file, dpi=150, bbox_inches='tight') # Use output_file variable
        print(f"\nVisual report successfully saved to {output_file}")
        plt.close(fig) # Close the figure to free memory

    except Exception as e:
        print(f"Error creating visual report: {e}")
        # Optionally, close any open plot if an error occurred
        plt.close()


# --- Main Execution ---
if __name__ == "__main__":
    print("Starting Enhanced Grapevine Health Analysis System...")
    start_total_time = time.time()

    # 1. Validate input files and load model
    if not os.path.exists(model_path):
        print(f"ERROR: YOLO model not found at {model_path}")
        exit()
    if not os.path.exists(image_path):
        print(f"ERROR: Input image not found at {image_path}")
        exit()

    print(f"Loading model: {model_path}")
    model = YOLO(model_path)
    model_names = model.names if hasattr(model, 'names') else {}
    print(f"Model loaded. Class names: {model_names}")

    # 2. Read the input image
    print(f"Reading image: {image_path}")
    image_bgr = cv2.imread(image_path)
    if image_bgr is None:
        print(f"ERROR: Could not read image file {image_path}")
        exit()
    h_img, w_img, _ = image_bgr.shape
    print(f"Image dimensions: {w_img}x{h_img}")

    # 3. Run leaf detection
    print("Running leaf detection...")
    start_detect_time = time.time()
    yolo_result = model(image_bgr, conf=confidence_threshold)
    end_detect_time = time.time()
    print(f"Detection completed in {end_detect_time - start_detect_time:.2f} seconds.")

    # 4. Extract leaf features (including health classification)
    print("Extracting leaf features and classifying health...")
    # Placeholder function definition (replace with your actual implementation if needed)
    def extract_leaf_features(image_bgr, result, model_names):
        features = []
        hsv_image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
        print(f"Processing {len(result[0].boxes)} detected boxes...")

        for i, box in enumerate(result[0].boxes):
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            confidence = box.conf[0].item()
            class_id = int(box.cls[0].item())
            class_name = model_names.get(class_id, f"Class_{class_id}")

            # Ensure crop coordinates are valid
            y1, y2 = max(0, y1), min(h_img, y2)
            x1, x2 = max(0, x1), min(w_img, x2)
            if y1 >= y2 or x1 >= x2:
                 print(f"  Skipping invalid box {i+1} with coordinates: ({x1},{y1}),({x2},{y2})")
                 continue # Skip if dimensions are invalid

            leaf_crop_hsv = hsv_image[y1:y2, x1:x2]

            # Calculate mean HSV, handle potential division by zero if crop is empty
            if leaf_crop_hsv.size > 0:
                 h_mean, s_mean, v_mean, _ = cv2.mean(leaf_crop_hsv)
            else:
                 print(f"  Warning: Box {i+1} resulted in an empty crop.")
                 h_mean, s_mean, v_mean = 0, 0, 0


            # --- Health Classification Logic (as per user modifications) ---
            health_label = "Indeterminate"
            if s_mean < 50 or v_mean < 70:
                health_label = "Pale/Stressed"
            elif 36 <= h_mean <= 41: # Narrowed "Healthy" range based on test6
                health_label = "Healthy"
            elif 20 <= h_mean <= 34: # Original "Chlorotic" range
                health_label = "Chlorotic"
            # --- End Health Classification Logic ---

            is_healthy = (health_label == "Healthy")

            features.append({
                'image': os.path.basename(image_path),
                'leaf_index': i + 1,
                'health_label': health_label,
                'is_healthy': is_healthy,
                'hue_mean': round(h_mean, 2),
                'saturation_mean': round(s_mean, 2),
                'value_mean': round(v_mean, 2),
                'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
                'confidence': round(confidence, 3),
                'detected_class': class_name # Usually 'grapevine_leaf'
            })
            # print(f"  Processed Box {i+1}: Label={health_label}, Conf={confidence:.2f}, Coords=({x1},{y1}),({x2},{y2})")
        print(f"Extracted features for {len(features)} leaves.")
        return features

    leaf_features = extract_leaf_features(image_bgr, yolo_result, model_names)

    # --- ADDED: Draw Bounding Boxes and Labels on the image ---
    print(f"Drawing results on image and saving to {output_image_file}...")
    output_image_annotated = image_bgr.copy() # Work on a copy

    for feature in leaf_features:
        x1, y1, x2, y2 = feature['x1'], feature['y1'], feature['x2'], feature['y2']
        label = feature['health_label']
        confidence = feature['confidence']
        box_color = LABEL_COLORS.get(label, (128, 128, 128)) # Get color from map

        # Draw the bounding box
        cv2.rectangle(output_image_annotated, (x1, y1), (x2, y2), box_color, 2) # Thickness 2

        # Prepare text label
        text = f"{label} ({confidence:.2f})"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness = 1

        # Get text size to draw background rectangle
        (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)

        # Position the label slightly above the box, handle top edge case
        label_y = y1 - 10 if y1 > 20 else y1 + text_height + 5 # Adjust if box is near top

        # Draw background rectangle for text
        cv2.rectangle(output_image_annotated, (x1, label_y - text_height - baseline + 1),
                      (x1 + text_width, label_y + baseline -1), box_color, cv2.FILLED)

        # Draw the text
        cv2.putText(output_image_annotated, text, (x1, label_y -5 ), font, font_scale, TEXT_COLOR, thickness, cv2.LINE_AA)

    # Save the annotated image
    try:
        cv2.imwrite(output_image_file, output_image_annotated)
        print(f"Annotated image saved successfully to {output_image_file}")
    except Exception as e:
        print(f"ERROR saving annotated image: {e}")
    # --- END Added Drawing Section ---


    # 5. Read environmental data
    env_data = read_environmental_data(env_data_path)

    # 6. Analyze causes
    causes = analyze_causes(leaf_features, env_data)

    # 7. Generate recommendations
    recommendations = generate_recommendations(causes, env_data)

    # 8. Save recommendations (JSON)
    save_recommendations(recommendations, recommendation_output)

    # 9. Create visual report (Matplotlib Image)
    create_visual_report(leaf_features, env_data, causes, recommendations, output_file=report_image_file) # Use specific variable
    

    # 10. Save leaf features (CSV) - Optional: Add function call if needed
    if leaf_features:
         try:
             df_features = pd.DataFrame(leaf_features)
             df_features.to_csv(output_csv_file, index=False)
             print(f"\nLeaf features data saved to {output_csv_file}")
         except Exception as e:
             print(f"Error saving leaf features CSV: {e}")


    end_total_time = time.time()
    print(f"\n--------------------------------------------------")
    print(f"Enhanced analysis completed in {end_total_time - start_total_time:.2f} seconds")
    print(f"Outputs:")
    print(f"  - Annotated Image:   {output_image_file}")
    print(f"  - Recommendations:   {recommendation_output}")
    print(f"  - Visual Report:     {report_image_file}")
    print(f"  - Leaf Features CSV: {output_csv_file}")
    print(f"--------------------------------------------------")


# --- Integration with Web or Mobile App (Placeholder) ---
def create_web_api(app_framework='flask'):
    """ Placeholder """
    pass

# --- Sample function to trigger immediate intervention (Placeholder) ---
def trigger_automatic_intervention(recommendations):
    """ Placeholder """
    pass
