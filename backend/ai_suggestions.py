import google.generativeai as genai
import os

# Configure Gemini API
GEMINI_API_KEY = "AIzaSyB1zimcepTRm0-254zuO-pSrXGGCjxF4Lg"
genai.configure(api_key=GEMINI_API_KEY)

def get_full_disease_name(abbr):
    mapping = {
        'CT': 'Cataract',  # New
        'GL': 'Glaucoma',  # New
        'DR': 'Diabetic Retinopathy',
        'MH': 'Macular Hole',
        'ODC': 'Optic Disc Cupping',
        'TSLN': 'Tessellation',
        'DN': 'Drusen',
        'MYA': 'Myopia (High Myopia)',
        'ARMD': 'Age-Related Macular Degeneration',
        'BRVO': 'Branch Retinal Vein Occlusion',
        'ODP': 'Optic Disc Pallor',
        'ODE': 'Optic Disc Edema',
        'NORMAL': 'Normal',
        'RVO': 'Retinal Vein Occlusion',
        'DIABETIC_RETINOPATHY': 'Diabetic Retinopathy',
        'CATARACT': 'Cataract',
        'GLAUCOMA': 'Glaucoma'
    }
    return mapping.get(str(abbr).upper().strip(), abbr)

def generate_health_suggestion(mode: str, status: str, risk_level: str, predictions: dict = None, metrics: dict = None):
    """
    Generate AI-powered health suggestions based on diagnostic results.
    """
    try:
        # Map abbreviations to full names for better AI context
        display_status = get_full_disease_name(status)
        
        full_predictions = {}
        if predictions:
            full_predictions = {get_full_disease_name(k): v for k, v in predictions.items()}

        # Create context-aware prompt based on mode
        prompt = f"""You are a compassionate medical AI assistant providing health suggestions for Eye Diseases.
    Base your advice on clinical guidelines (e.g., American Academy of Ophthalmology, Weinreb et al. 2014 for Glaucoma, Aliseda et al. 2008 for Diabetic Retinopathy).

Analysis Type: {mode.upper()}
Result: {display_status}
Risk Level: {risk_level}
"""
        
        if full_predictions:
            prompt += f"\nDetailed Predictions (Probability Scores): {full_predictions}"
        
        if metrics:
            prompt += f"\nPatient Metrics: {metrics}"
        
        prompt += """

Please provide:
1. A brief, reassuring interpretation of the result (2-3 sentences)
2. 3-4 actionable health recommendations tailored to this result
3. When to seek medical attention (if applicable)

Keep the tone professional yet warm and encouraging. Even for normal results, provide preventive health tips.
Format your response in clear, easy-to-read bullet points.
Keep the total response under 200 words.
"""
        
        # Generate response using Gemini
        model = genai.GenerativeModel('gemini-1.5-flash')
        response = model.generate_content(prompt)
        
        return response.text
        
    except Exception as e:
        # Fallback suggestions if API fails
        return get_fallback_suggestion(mode, status, risk_level)

def get_fallback_suggestion(mode: str, status: str, risk_level: str):
    """Provide basic fallback suggestions if API fails"""
    
    fallback_suggestions = {
        "eye": {
            "HIGH": "⚠️ Your eye screening indicates potential concerns. Please consult an ophthalmologist for a comprehensive examination. Early detection is key for preserving vision.",
            "LOW": "✓ Your eye screening looks good! Maintain eye health by getting regular check-ups, protecting eyes from UV light, eating a balanced diet rich in vitamins A and C, and taking breaks during screen time.",
            "MEDIUM": "⚠️ There are some signs that may require attention. It is recommended to schedule a follow-up with an eye care professional."
        }
    }
    
    # Default to eye suggestions or a generic message
    suggestion_map = fallback_suggestions.get(mode, fallback_suggestions.get("eye"))
    return suggestion_map.get(risk_level, "Please consult a healthcare professional for personalized advice.")
