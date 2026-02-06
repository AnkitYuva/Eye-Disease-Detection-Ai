def calculate_risk(predictions, mode="eye"):
    """
    Calculates the risk level and overall status for Eye Disease.
    Argument 'mode' is kept for backward compatibility but unused.
    """
    # Define normal keys
    NORMAL_KEYS = ['normal']
    
    # Filter out non-numeric values (like 'heatmap', 'error')
    probabilities = {k: v for k, v in predictions.items() if isinstance(v, (int, float))}
    
    if not probabilities:
        return {"risk_level": "LOW", "status": "UNKNOWN"}

    # Identify top prediction
    top_class = max(probabilities, key=probabilities.get)
    top_class_lower = top_class.lower()
    is_top_class_normal = any(n in top_class_lower for n in NORMAL_KEYS)
    
    # Disease probabilities (excluding normals)
    disease_probs = {k: v for k, v in probabilities.items() if not any(n in k.lower() for n in NORMAL_KEYS)}
    max_disease_prob = max(disease_probs.values()) if disease_probs else 0.0

    # Disease Severity Mapping
    HIGH_RISK_DISEASES = ['DR', 'MH', 'GL', 'CT', 'ARMD', 'RVO', 'BRVO', 'ODC', 'ODE', 'DIABETIC_RETINOPATHY', 'GLAUCOMA', 'CATARACT']
    MEDIUM_RISK_DISEASES = ['TSLN', 'DN', 'ODP', 'MYA']

    # If the top class is normal, then it is Low Risk... UNLESS a disease has significant probability
    if is_top_class_normal:
        # SAFETY NET: Check if any disease has > 25% probability
        potential_diseases = {k: v for k, v in disease_probs.items() if v > 0.25}
        
        if potential_diseases:
            # Override Normal!
            top_disease = max(potential_diseases, key=potential_diseases.get)
            status = top_disease
            if any(d in top_disease.upper() for d in HIGH_RISK_DISEASES):
                risk_level = "HIGH"
            else:
                risk_level = "MEDIUM"
        else:
            status = "NORMAL"
            risk_level = "LOW"
    else:
        # If top class is a disease
        status = top_class
        
        # Determine Base Risk by Disease Severity
        if any(d in top_class.upper() for d in HIGH_RISK_DISEASES):
            risk_level = "HIGH"
        elif any(d in top_class.upper() for d in MEDIUM_RISK_DISEASES):
            risk_level = "MEDIUM"
        else:
            risk_level = "MEDIUM" # Default for unknown non-normal classes

        # Boost by confidence? (Optional, but if it's high severity, it stays high)
        if max_disease_prob > 0.8:
            pass # Already high or medium, keep as is
        elif max_disease_prob < 0.4:
             # If very low confidence, maybe downgrade to Medium instead of High?
             # But for medical safety, better to over-warn.
             pass

    return {
        "risk_level": risk_level,
        "status": status
    }
