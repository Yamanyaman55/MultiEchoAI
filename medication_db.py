
# Medication Database for Myocardial Infarction (Guideline-based)

# Drug Categories
CATEGORIES = {
    "Antiplatelet": "Pıhtılaşmayı önleyici ilaçlar",
    "Beta-Blocker": "Kalp hızını ve kan basıncını düzenleyici ilaçlar",
    "Statin": "Kolesterol düşürücü ve plak stabilizasyonu sağlayan ilaçlar",
    "ACE Inhibitor": "Kalp yükünü azaltan ve tansiyonu düzenleyen ilaçlar",
    "Lifestyle": "Yaşam tarzı ve diyet önerileri"
}

# Medication List (Mock Database)
# Each entry: Name, Dosage, Purpose, Contraindications
MEDICATIONS = [
    {
        "id": "asa",
        "category": "Antiplatelet",
        "name": "Aspirin",
        "dosage": "100 mg (Günde 1 kez)",
        "purpose": "Kan sulandırıcı, ikincil koruma",
        "contraindications": ["Aktif kanama", "Alerji", "Mide ülseri"]
    },
    {
        "id": "clopi",
        "category": "Antiplatelet",
        "name": "Clopidogrel",
        "dosage": "75 mg (Günde 1 kez)",
        "purpose": "Stent takılan hastalarda pıhtı önleyici",
        "contraindications": ["Aktif kanama"]
    },
    {
        "id": "meto",
        "category": "Beta-Blocker",
        "name": "Metoprolol",
        "dosage": "50 mg (Sabah-Akşam)",
        "purpose": "Kalp hızını kontrol altına alma",
        "contraindications": ["Bradikardi (<60 nabız)", "Hipotansiyon", "Astım"]
    },
    {
        "id": "ator",
        "category": "Statin",
        "name": "Atorvastatin",
        "dosage": "40-80 mg (Akşam)",
        "purpose": "Yüksek doz statin tedavisi",
        "contraindications": ["Aktif karaciğer hastalığı", "Gebelik"]
    },
    {
        "id": "rami",
        "category": "ACE Inhibitor",
        "name": "Ramipril",
        "dosage": "2.5 - 5 mg (Günde 1 kez)",
        "purpose": "Kalp yetmezliğini önleme ve tansiyon kontrolü",
        "contraindications": ["Gebelik", "Böbrek yetmezliği (ileri evre)", "Hiperkalemi"]
    }
]

# Lifestyle Advice
LIFESTYLE_ADVICE = {
    "Healthy": [
        "Haftada en az 150 dakika orta tempolu yürüyüş.",
        "Tuz tüketimini günde 5 gramın altında tutun.",
        "Mevsim sebze ve meyvelerine ağırlık verin (Akdeniz diyeti).",
        "Sigara ve alkolden uzak durun."
    ],
    "Risk": [
        "Tuzsuz diyete tam uyum sağlayın (<3g/gün).",
        "Doymuş yağlardan (tereyağı, kuyruk yağı) kaçının.",
        "İlk 1 ay ağır efor gerektiren işlerden uzak durun.",
        "Doktor kontrolünde kardiyak rehabilitasyon programına katılın.",
        "Sigarayı bırakma polikliniğine başvurun."
    ]
}

def get_medications_by_condition(is_mi_risk, risk_factors):
    """
    Returns a list of recommended medications based on the diagnosis and risk factors.
    """
    if not is_mi_risk:
        return [] # No meds for healthy people usually, or just supplements if requested
    
    recommended = []
    
    # Standard MI Protocol (Simplistic)
    # Always Aspirin + Statin for MI/ACS
    recommended.append(get_med_by_id("asa"))
    recommended.append(get_med_by_id("ator"))
    
    # Beta blocker if no asthma and High BP or just standard MI protocol
    if "Astım" not in risk_factors:
        recommended.append(get_med_by_id("meto"))
        
    # Add second antiplatelet if high risk/stent assumed
    recommended.append(get_med_by_id("clopi"))
    
    return recommended

def get_med_by_id(med_id):
    for m in MEDICATIONS:
        if m["id"] == med_id:
            return m
    return None

def get_lifestyle_advice(is_mi_risk):
    if is_mi_risk:
        return LIFESTYLE_ADVICE["Risk"]
    else:
        return LIFESTYLE_ADVICE["Healthy"]
