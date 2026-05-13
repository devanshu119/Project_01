# file: scripts/severity_classifier.py
"""
Oil Spill Severity Classification Engine.

Computes a multi-factor severity score (0-100) based on:
    1. Total spill area (km2)
    2. Distance to nearest coastline (km)
    3. Number of discrete spill regions
    4. Spill density (coverage ratio in affected area)

Outputs a severity level: CRITICAL | HIGH | MODERATE | LOW | MINIMAL
"""

AREA_BRACKETS = [0.01, 0.1, 1.0, 10.0]
COAST_BRACKETS = [100.0, 50.0, 20.0, 5.0]
COUNT_BRACKETS = [1, 3, 5, 10]
DENSITY_BRACKETS = [0.05, 0.15, 0.30, 0.50]

WEIGHTS = {"area": 0.35, "coast_distance": 0.30, "num_spills": 0.15, "density": 0.20}
SEVERITY_LEVELS = ["MINIMAL", "LOW", "MODERATE", "HIGH", "CRITICAL"]
SEVERITY_COLORS = {"MINIMAL": "#4CAF50", "LOW": "#8BC34A", "MODERATE": "#FFC107", "HIGH": "#FF9800", "CRITICAL": "#F44336"}


def _bracket_score(value, brackets, invert=False):
    """Map a value to a 0-100 score based on bracket thresholds."""
    if invert:
        if value <= brackets[3]: return 100.0
        elif value <= brackets[2]: return 75.0 + 25.0 * (brackets[2] - value) / max(brackets[2] - brackets[3], 0.01)
        elif value <= brackets[1]: return 50.0 + 25.0 * (brackets[1] - value) / max(brackets[1] - brackets[2], 0.01)
        elif value <= brackets[0]: return 25.0 + 25.0 * (brackets[0] - value) / max(brackets[0] - brackets[1], 0.01)
        else: return max(0.0, 25.0 * (1.0 - (value - brackets[0]) / brackets[0]))
    else:
        if value >= brackets[3]: return 100.0
        elif value >= brackets[2]: return 75.0 + 25.0 * (value - brackets[2]) / max(brackets[3] - brackets[2], 0.01)
        elif value >= brackets[1]: return 50.0 + 25.0 * (value - brackets[1]) / max(brackets[2] - brackets[1], 0.01)
        elif value >= brackets[0]: return 25.0 + 25.0 * (value - brackets[0]) / max(brackets[1] - brackets[0], 0.01)
        else: return max(0.0, 25.0 * value / max(brackets[0], 0.01))


def classify_severity(total_area_km2, distance_to_coast_km=999.0, num_spills=1, oil_pixel_ratio=0.0):
    """
    Classify the severity of detected oil spills.
    
    Returns dict with: score, level, color, factors, assessment, recommendations
    """
    area_score = _bracket_score(total_area_km2, AREA_BRACKETS)
    coast_score = _bracket_score(distance_to_coast_km, COAST_BRACKETS, invert=True)
    count_score = _bracket_score(num_spills, COUNT_BRACKETS)
    density_score = _bracket_score(oil_pixel_ratio, DENSITY_BRACKETS)

    composite = (WEIGHTS["area"] * area_score + WEIGHTS["coast_distance"] * coast_score +
                 WEIGHTS["num_spills"] * count_score + WEIGHTS["density"] * density_score)
    composite = min(100.0, max(0.0, composite))

    if composite >= 80: level_idx = 4
    elif composite >= 60: level_idx = 3
    elif composite >= 40: level_idx = 2
    elif composite >= 20: level_idx = 1
    else: level_idx = 0

    level = SEVERITY_LEVELS[level_idx]
    color = SEVERITY_COLORS[level]

    templates = {
        "CRITICAL": f"CRITICAL: {num_spills} oil spill(s) covering {total_area_km2:.4f} km2 at {distance_to_coast_km:.1f} km from coast. Immediate response required.",
        "HIGH": f"HIGH SEVERITY: {num_spills} spill(s) totaling {total_area_km2:.4f} km2. Distance to coast: {distance_to_coast_km:.1f} km. Rapid deployment recommended.",
        "MODERATE": f"MODERATE: {num_spills} spill(s) detected ({total_area_km2:.4f} km2), {distance_to_coast_km:.1f} km from coast. Containment planning advised.",
        "LOW": f"LOW: Minor spill activity ({total_area_km2:.4f} km2, {num_spills} region(s)). Coast distance: {distance_to_coast_km:.1f} km. Continue monitoring.",
        "MINIMAL": f"MINIMAL: Trace spill indicators ({total_area_km2:.4f} km2). Natural dispersion likely.",
    }

    recs_map = {
        "CRITICAL": ["Deploy emergency response team", "Activate coastal barriers", "Notify maritime authorities", "Begin aerial surveillance", "Prepare wildlife rescue"],
        "HIGH": ["Alert response team", "Initiate containment planning", "Increase monitoring frequency", "Notify authorities"],
        "MODERATE": ["Continue satellite monitoring", "Prepare contingency plans", "Assess spill source"],
        "LOW": ["Maintain routine surveillance", "Log incident for trend analysis"],
        "MINIMAL": ["Continue standard monitoring"],
    }

    recs = recs_map.get(level, ["Monitor situation"])
    if distance_to_coast_km < 10 and level != "CRITICAL":
        recs.insert(0, "Close proximity to coast - escalate monitoring priority")

    return {
        "score": round(composite, 1),
        "level": level,
        "color": color,
        "factors": {
            "area_score": round(area_score, 1), "coast_distance_score": round(coast_score, 1),
            "count_score": round(count_score, 1), "density_score": round(density_score, 1),
        },
        "assessment": templates.get(level, f"Severity: {level}"),
        "recommendations": recs,
    }


if __name__ == "__main__":
    import json
    result = classify_severity(total_area_km2=2.5, distance_to_coast_km=15.0, num_spills=3, oil_pixel_ratio=0.12)
    print(json.dumps(result, indent=2))
