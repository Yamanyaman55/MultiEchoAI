
import medication_db
import datetime
from fpdf import FPDF

def generate_treatment_plan(patient_name, diagnosis_risk, risk_factors):
    """
    Generates a structured dictionary containing the treatment plan.
    """
    is_risk = (diagnosis_risk == "Riskli") or (diagnosis_risk == 1)
    
    meds = medication_db.get_medications_by_condition(is_risk, risk_factors)
    advice = medication_db.get_lifestyle_advice(is_risk)
    
    return {
        "patient_name": patient_name,
        "date": datetime.datetime.now().strftime("%d-%m-%Y"),
        "diagnosis": "Akut Koroner Sendrom / MI" if is_risk else "Normal Kardiyak Fonksiyon",
        "medications": meds,
        "advice": advice,
        "is_risk": is_risk
    }

def create_prescription_pdf(plan_data):
    """
    Generates a PDF file for the prescription using FPDF.
    """
    
    def clean_tr(text):
        """Standardize Turkish characters for FPDF (Latin-1)"""
        replacements = {
            'ğ': 'g', 'Ğ': 'G', 'ş': 's', 'Ş': 'S', 'ı': 'i', 'İ': 'I',
            'ç': 'c', 'Ç': 'C', 'ö': 'o', 'Ö': 'O', 'ü': 'u', 'Ü': 'U',
            '✅': '[OK]', '⚠️': '[!]', '🧠': '', '🏥': '', '📄': '', '📥': '', '🔍': '', '📊': '', '🧪': '', '👨‍⚕️': '', '💊': '',
            '⚡': '', '📋': '', '🛡️': ''
        }
        for char, replacement in replacements.items():
            text = text.replace(char, replacement)
        return text.encode('latin-1', 'ignore').decode('latin-1')

    class RxPDF(FPDF):
        def header(self):
            self.set_font('Arial', 'B', 16)
            self.cell(0, 10, clean_tr("E-RECETE / TEDAVI PLANI"), 0, 1, 'C')
            self.set_font('Arial', 'I', 10)
            self.cell(0, 10, clean_tr("MultiEchoAI - Kardiyoloji Karar Destek Sistemi"), 0, 1, 'C')
            self.ln(5)
            self.line(10, 30, 200, 30)
            self.ln(10)

        def footer(self):
            self.set_y(-15)
            self.set_font('Arial', 'I', 8)
            self.cell(0, 10, clean_tr(f'Sayfa {self.page_no()} - Bu belge elektronik imza yerine gecmez.'), 0, 0, 'C')

    pdf = RxPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=11)
    
    # Patient Info
    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 10, clean_tr(f"Hasta Adi: {plan_data['patient_name']}"), 0, 1)
    pdf.cell(0, 10, clean_tr(f"Tarih: {plan_data['date']}"), 0, 1)
    pdf.cell(0, 10, clean_tr(f"Tani: {plan_data['diagnosis']}"), 0, 1)
    pdf.ln(5)
    
    # Medications
    if plan_data['medications']:
        pdf.set_fill_color(240, 240, 240)
        pdf.set_font("Arial", "B", 12)
        pdf.cell(0, 10, clean_tr("ILAC PROTOKOLU"), 0, 1, 'L', fill=True)
        pdf.ln(2)
        
        pdf.set_font("Arial", size=10)
        # Table Header
        pdf.set_font("Arial", "B", 10)
        pdf.cell(40, 8, clean_tr("Ilac Adi"), 1)
        pdf.cell(50, 8, clean_tr("Dozaj"), 1)
        pdf.cell(60, 8, clean_tr("Kullanim Amaci"), 1)
        pdf.ln()
        
        pdf.set_font("Arial", size=10)
        for med in plan_data['medications']:
            pdf.cell(40, 8, clean_tr(med['name']), 1)
            pdf.cell(50, 8, clean_tr(med['dosage']), 1)
            pdf.cell(60, 8, clean_tr(med['purpose']), 1)
            pdf.ln()
        pdf.ln(5)
    
    # Advices
    pdf.set_fill_color(240, 240, 240)
    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 10, clean_tr("YASAM TARZI VE ONERILER"), 0, 1, 'L', fill=True)
    pdf.ln(2)
    
    pdf.set_font("Arial", size=10)
    for item in plan_data['advice']:
        pdf.multi_cell(0, 8, clean_tr(f"- {item}"))
        
    # Warning
    pdf.ln(10)
    pdf.set_text_color(200, 0, 0)
    pdf.set_font("Arial", "B", 10)
    pdf.multi_cell(0, 10, clean_tr("UYARI: Bu recete Yapay Zeka tarafindan oneri niteliginde olusturulmustur. Uzman doktor onayi olmadan kullanilamaz."))
    
    return pdf.output(dest='S').encode('latin-1')
