"""
Templates de conseils médicaux personnalisés.
Disponibles en Français et en Anglais.
"""

# ---------------------------------------------------------------------------
# Français
# ---------------------------------------------------------------------------

ADVICE_FR = {
    "normal": {
        "status": "CŒUR NORMAL",
        "color": "green",
        "emoji": "✅",
        "message": (
            "Votre radiographie montre un cœur de taille normale. "
            "La silhouette cardiaque est dans les limites physiologiques acceptées."
        ),
        "ctr_message": "Ratio Cardio-Thoracique < 0.50 → Normal",
        "recommendations": [
            "Adoptez un mode de vie sain (alimentation équilibrée, exercice régulier)",
            "Effectuez un bilan cardiaque annuel chez votre médecin traitant",
            "Consultez en cas de symptômes : essoufflement, douleurs thoraciques, palpitations",
            "Évitez le tabac et limitez la consommation d'alcool",
            "Maintenez un poids corporel sain (IMC 18.5–24.9)",
        ],
        "warning": "⚠️  Ce diagnostic est une aide médicale, consultez votre médecin pour confirmation.",
    },

    "cardiomegalie_leger": {
        "status": "⚠️  CARDIOMÉGALIE LÉGÈRE",
        "color": "orange",
        "emoji": "⚠️",
        "message": (
            "Votre radiographie montre un léger élargissement du cœur. "
            "Un suivi médical rapproché est recommandé."
        ),
        "ctr_message": "Ratio Cardio-Thoracique 0.50–0.55 → Léger",
        "possible_causes": [
            "Hypertension artérielle débutante",
            "Surcharge pondérale",
            "Anémie chronique",
            "Effort physique intense prolongé (cœur d'athlète)",
        ],
        "recommendations": [
            "Consultez votre médecin traitant dans les prochains jours",
            "Surveillez votre pression artérielle régulièrement",
            "Réduisez votre consommation de sel (<5g/jour)",
            "Pratiquez une activité physique modérée (marche, natation)",
            "Évitez le stress et le surmenage",
        ],
        "additional_tests": [
            "Échocardiographie transthoracique",
            "Électrocardiogramme (ECG)",
            "Bilan lipidique et glycémique",
            "Mesure ambulatoire de la pression artérielle (MAPA)",
        ],
        "warning": "⚠️  Consultez votre médecin pour une évaluation complémentaire.",
    },

    "cardiomegalie_modere": {
        "status": "⚠️  CARDIOMÉGALIE MODÉRÉE",
        "color": "red",
        "emoji": "⚠️",
        "message": (
            "Votre radiographie montre un élargissement modéré du cœur. "
            "Une consultation médicale urgente est nécessaire."
        ),
        "ctr_message": "Ratio Cardio-Thoracique 0.55–0.60 → Modéré",
        "possible_causes": [
            "Hypertension artérielle",
            "Insuffisance cardiaque débutante",
            "Maladie valvulaire (mitrale, aortique)",
            "Cardiomyopathie dilatée",
        ],
        "recommendations": [
            "🆘  Consultez un cardiologue en urgence",
            "Évitez les efforts physiques intenses",
            "Surveillez votre tension artérielle quotidiennement",
            "Réduisez votre consommation de sel et de liquides",
            "Prenez vos médicaments antihypertenseurs si prescrits",
        ],
        "additional_tests": [
            "Échocardiographie Doppler complète",
            "Électrocardiogramme (ECG) + Holter",
            "Analyse sanguine : BNP/NT-proBNP, troponine",
            "IRM cardiaque",
        ],
        "warning": "⚠️  Consultez URGENTEMENT votre médecin ou aux urgences !",
    },

    "cardiomegalie_severe": {
        "status": "🔴  CARDIOMÉGALIE SÉVÈRE",
        "color": "red",
        "emoji": "🔴",
        "message": (
            "Votre radiographie montre un élargissement important du cœur. "
            "Rendez-vous immédiatement aux urgences ou appelez le 15."
        ),
        "ctr_message": "Ratio Cardio-Thoracique > 0.60 → Sévère",
        "possible_causes": [
            "Insuffisance cardiaque décompensée",
            "Cardiomyopathie dilatée avancée",
            "Péricardite avec épanchement",
            "Valvulopathie sévère",
        ],
        "recommendations": [
            "🚨  APPELEZ LE 15 (SAMU) ou le 18 (Pompiers) IMMÉDIATEMENT",
            "🆘  Rendez-vous aux urgences cardiaques",
            "Ne faites aucun effort physique",
            "Restez assis ou allongé",
            "Ne prenez aucun médicament sans avis médical",
        ],
        "additional_tests": [
            "Échocardiographie en urgence",
            "Cathétérisme cardiaque",
            "IRM cardiaque",
            "Coronarographie",
            "Analyse sanguine en urgence (BNP, troponine, D-dimères)",
        ],
        "warning": "🚨  URGENCE ABSOLUE – Appelez le 15 maintenant !",
    },
}

# ---------------------------------------------------------------------------
# Anglais
# ---------------------------------------------------------------------------

ADVICE_EN = {
    "normal": {
        "status": "NORMAL HEART",
        "color": "green",
        "emoji": "✅",
        "message": (
            "Your chest X-ray shows a heart of normal size. "
            "The cardiac silhouette is within accepted physiological limits."
        ),
        "ctr_message": "Cardiothoracic Ratio < 0.50 → Normal",
        "recommendations": [
            "Maintain a healthy lifestyle (balanced diet, regular exercise)",
            "Annual cardiac checkup with your GP",
            "Consult if symptoms appear: shortness of breath, chest pain, palpitations",
            "Avoid smoking and limit alcohol",
            "Maintain a healthy body weight (BMI 18.5–24.9)",
        ],
        "warning": "⚠️  This is an AI-assisted diagnosis. Please consult your doctor for confirmation.",
    },

    "cardiomegalie_leger": {
        "status": "⚠️  MILD CARDIOMEGALY",
        "color": "orange",
        "emoji": "⚠️",
        "message": (
            "Your chest X-ray shows mild cardiac enlargement. "
            "Closer medical follow-up is recommended."
        ),
        "ctr_message": "Cardiothoracic Ratio 0.50–0.55 → Mild",
        "possible_causes": [
            "Early hypertension",
            "Overweight / obesity",
            "Chronic anemia",
            "Athlete's heart (prolonged intense exercise)",
        ],
        "recommendations": [
            "See your GP within the next few days",
            "Monitor your blood pressure regularly",
            "Reduce sodium intake (<5g/day)",
            "Moderate physical activity (walking, swimming)",
            "Avoid stress and overwork",
        ],
        "additional_tests": [
            "Transthoracic echocardiography",
            "Electrocardiogram (ECG)",
            "Lipid and glucose blood panel",
            "Ambulatory blood pressure monitoring (ABPM)",
        ],
        "warning": "⚠️  Please see your doctor for further evaluation.",
    },

    "cardiomegalie_modere": {
        "status": "⚠️  MODERATE CARDIOMEGALY",
        "color": "red",
        "emoji": "⚠️",
        "message": (
            "Your chest X-ray shows moderate cardiac enlargement. "
            "Urgent medical consultation is required."
        ),
        "ctr_message": "Cardiothoracic Ratio 0.55–0.60 → Moderate",
        "possible_causes": [
            "Hypertension",
            "Early heart failure",
            "Valvular disease (mitral, aortic)",
            "Dilated cardiomyopathy",
        ],
        "recommendations": [
            "🆘  Urgently consult a cardiologist",
            "Avoid intense physical exertion",
            "Monitor blood pressure daily",
            "Reduce sodium and fluid intake",
            "Take antihypertensive medication if prescribed",
        ],
        "additional_tests": [
            "Complete Doppler echocardiography",
            "ECG + Holter monitor",
            "Blood tests: BNP/NT-proBNP, troponin",
            "Cardiac MRI",
        ],
        "warning": "⚠️  Seek URGENT medical attention or go to A&E!",
    },

    "cardiomegalie_severe": {
        "status": "🔴  SEVERE CARDIOMEGALY",
        "color": "red",
        "emoji": "🔴",
        "message": (
            "Your chest X-ray shows significant cardiac enlargement. "
            "Go to the emergency room immediately or call 999."
        ),
        "ctr_message": "Cardiothoracic Ratio > 0.60 → Severe",
        "possible_causes": [
            "Decompensated heart failure",
            "Advanced dilated cardiomyopathy",
            "Pericardial effusion",
            "Severe valvulopathy",
        ],
        "recommendations": [
            "🚨  CALL 999 or your local emergency number IMMEDIATELY",
            "🆘  Go to cardiac A&E",
            "Do not exert yourself physically",
            "Stay seated or lying down",
            "Do not take any medication without medical advice",
        ],
        "additional_tests": [
            "Emergency echocardiography",
            "Cardiac catheterization",
            "Cardiac MRI",
            "Coronary angiography",
            "Emergency blood tests (BNP, troponin, D-dimers)",
        ],
        "warning": "🚨  ABSOLUTE EMERGENCY – Call emergency services now!",
    },
}

# ---------------------------------------------------------------------------
# Sélecteur
# ---------------------------------------------------------------------------

def get_advice(class_idx: int, ctr: float, lang: str = "fr") -> dict:
    """
    Retourne le template de conseils approprié selon la classe IA et le CTR.

    Parameters
    ----------
    class_idx : 0 = Normal, 1 = Cardiomégalie
    ctr       : valeur du ratio cardio-thoracique
    lang      : "fr" | "en"
    """
    db = ADVICE_FR if lang == "fr" else ADVICE_EN

    if class_idx == 0:
        return db["normal"]

    # Cardiomégalie : niveau de sévérité selon CTR
    if ctr < 0.55:
        return db["cardiomegalie_leger"]
    elif ctr < 0.60:
        return db["cardiomegalie_modere"]
    else:
        return db["cardiomegalie_severe"]
