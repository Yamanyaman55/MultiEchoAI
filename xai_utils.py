import shap
import numpy as np
import matplotlib.pyplot as plt
import io

import requests

def upload_file_to_cloud(file_bytes, filename="report.pdf"):
    """
    Uploads a file to a temporary, secure cloud storage (file.io) for easy sharing.
    Best for demos and ephemeral sharing.
    Links are valid for 14 days or 1 download (auto-burn).
    """
    try:
        url = 'https://file.io'
        files = {'file': (filename, file_bytes)}
        response = requests.post(url, files=files)
        
        if response.status_code == 200:
            return response.json().get('link')
        else:
            return None
    except Exception as e:
        print(f"Upload error: {e}")
        return None

def compute_shap_values(model, sample, background_data=None):
    """
    Computes SHAP values for a given sample using the provided model.
    
    Args:
        model: The trained machine learning model (sklearn or keras).
        X_background: Background data for the explainer (optional). 
                      If None, we assume the model is a tree-based model or handle appropriately.
                      For KernelExplainer, a summary (kmeans) of train data is recommended.
    
    Returns:
        shap_values: The computed SHAP values.
        expected_value: The base value (expected value) of the model.
        explainer: The explainer object used.
    """
    # Ensure input is 2D
    if sample.ndim == 1:
        sample = sample.reshape(1, -1)
        
    try:
        # Try TreeExplainer first (fastest for Trees)
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(sample)
        
        # TreeExplainer depends on the library, sometimes returns list for classification
        if isinstance(shap_values, list):
             # For binary/multiclass, usually class 1 is the positive class we care about (MI)
            shap_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]
            expected_value = explainer.expected_value[1] if isinstance(explainer.expected_value, (list, np.ndarray)) else explainer.expected_value
        else:
            expected_value = explainer.expected_value
            
    except Exception as e:
        # Fallback to KernelExplainer (Model Agnostic, slower)
        # We need background data for KernelExplainer
        if background_data is None:
             # If no background provided, use a zero vector or similar (not ideal but avoids crash)
             background_data = np.zeros((1, sample.shape[1]))
        
        # Summarize background to speed up
        if len(background_data) > 100:
            background_data = shap.kmeans(background_data, 10)
            
        explainer = shap.KernelExplainer(model.predict, background_data)
        shap_values = explainer.shap_values(sample)
        
        # KernelExplainer also might return list
        if isinstance(shap_values, list):
            shap_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]
            expected_value = explainer.expected_value[1] if isinstance(explainer.expected_value, (list, np.ndarray)) else explainer.expected_value
        else:
            expected_value = explainer.expected_value

    return shap_values, expected_value, explainer

import plotly.graph_objects as go

def generate_bullseye_plot(risk_score=0.0):
    # AHA 17-Segment Left Ventricle Bullseye Plot rendering using Polar coordinates
    # This is the actual clinical standard for Echocardiography risk mapping.
    
    # Radii for concentric circles (drawn from outside in, overwriting center)
    r_basal = [3]*6
    theta_basal = [30, 90, 150, 210, 270, 330]
    
    r_mid = [2]*6
    theta_mid = [30, 90, 150, 210, 270, 330]
    
    r_apical = [1]*4
    theta_apical = [45, 135, 225, 315]
    
    r_apex = [0.3]
    theta_apex = [0]
    
    # Colors logic
    base_color = 'rgba(11, 22, 26, 0.4)'
    safe_color = '#00cfb8'
    danger_color = '#ff2a5f'
    
    if risk_score > 0.5:
        # High Risk: Highlight Inferior & Septal regions (Common MI spots)
        colors_basal = [base_color]*3 + [danger_color, danger_color, base_color]
        colors_mid   = [base_color]*3 + [danger_color, danger_color, base_color]
        colors_apical= [base_color]*2 + [danger_color, base_color]
        colors_apex  = [danger_color]
    else:
        # Healthy: Subdued safe colors distributed
        colors_basal = [base_color, safe_color, base_color, base_color, safe_color, base_color]
        colors_mid   = [safe_color, base_color, base_color, safe_color, base_color, base_color]
        colors_apical= [base_color, safe_color, base_color, safe_color]
        colors_apex  = [safe_color]

    fig = go.Figure()

    # Draw Outer Ring (Basal)
    fig.add_trace(go.Barpolar(
        r=r_basal, theta=theta_basal, width=60,
        marker_color=colors_basal, marker_line_color='#00ffcc', marker_line_width=1,
        opacity=0.9
    ))
    # Draw Middle Ring (Mid)
    fig.add_trace(go.Barpolar(
        r=r_mid, theta=theta_mid, width=60,
        marker_color=colors_mid, marker_line_color='#00ffcc', marker_line_width=1,
        opacity=0.9
    ))
    # Draw Inner Ring (Apical)
    fig.add_trace(go.Barpolar(
        r=r_apical, theta=theta_apical, width=90,
        marker_color=colors_apical, marker_line_color='#00ffcc', marker_line_width=1,
        opacity=0.9
    ))
    # Draw Core (Apex)
    fig.add_trace(go.Barpolar(
        r=r_apex, theta=theta_apex, width=360,
        marker_color=colors_apex, marker_line_color='#00ffcc', marker_line_width=1,
        opacity=1.0
    ))

    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=False, range=[0, 3.2]),
            angularaxis=dict(visible=False, direction="clockwise"),
            bgcolor='rgba(0,0,0,0)',
            hole=0.0
        ),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        barmode='overlay',
        margin=dict(t=10, b=10, l=10, r=10),
        showlegend=False,
        height=350
    )
    return fig

def plot_shap_radar(shap_values, expected_value, feature_names=None, show=False):
    if isinstance(shap_values, list):
        sv = shap_values[0]
    elif shap_values.ndim > 1:
        sv = shap_values[0]
    else:
        sv = shap_values
    
    sv = np.array(sv).flatten()
    indices = np.argsort(np.abs(sv))[-10:]
    
    vals = sv[indices]
    names = [f"Özellik {i}" for i in indices] if feature_names is None else [feature_names[i] for i in indices]
    
    abs_vals = np.abs(vals)
    colors = ['#ff2a5f' if x > 0 else '#00ffcc' for x in vals]
    
    fig = go.Figure()

    fig.add_trace(go.Scatterpolar(
        r=abs_vals,
        theta=names,
        fill='toself',
        fillcolor='rgba(0, 255, 204, 0.15)',
        line=dict(color='#00ffcc', width=2),
        marker=dict(color=colors, size=8, line=dict(color='white', width=1)),
        name='Etki Gücü'
    ))

    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, gridcolor='rgba(255,255,255,0.1)', tickfont=dict(color='rgba(255,255,255,0.3)'), showline=False),
            angularaxis=dict(gridcolor='rgba(255,255,255,0.1)', tickfont=dict(color='white', size=13)),
            bgcolor='rgba(0,0,0,0)'
        ),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='white'),
        margin=dict(l=50, r=50, t=30, b=30),
        showlegend=False,
        height=400
    )
    return fig

def generate_medical_report(patient_id, prediction_label, probability, key_features, severity="Bilinmiyor"):
    """
    Generates a automated medical report in Turkish.
    """
    
    import datetime
    date_str = datetime.datetime.now().strftime("%d-%m-%Y %H:%M")
    
    diagnosis = "MİYOKARD ENFAKTÜSÜ (KALP KRİZİ) RİSKİ" if prediction_label == 1 else "NORMAL / SAĞLIKLI"
    color = "red" if prediction_label == 1 else "green"
    
    report = f"""
    TIBBİ GÖRÜNTÜLEME VE YZ ANALİZ RAPORU
    --------------------------------------------------
    Tarih: {date_str}
    Hasta ID: {patient_id}
    Analiz Sistemi: MultiEchoAI - Akıllı Doktor Asistanı
    --------------------------------------------------
    
    BULGULAR:
    Yapay Zeka modeli tarafından yapılan analiz sonucunda:
    
    TANI: {diagnosis}
    GÜVEN SKORU: %{probability:.2f}
    
    DETAYLI ANALİZ:
    Sistemin kararına etki eden temel öznitelikler incelendiğinde,
    Active Polynomial özellik uzayında aşağıdaki değişimler dikkat çekmiştir:
    
    {key_features}
    
    SONUÇ VE ÖNERİLER:
    Bu rapor, yardımcı tanı sistemi tarafından üretilmiştir. 
    Kesin teşhis için uzman hekim görüşü ve ilave klinik testler (EKG, Troponin vb.) gereklidir.
    
    {'⚠️ DİKKAT: Yüksek risk tespit edilmiştir. Acil kardiyoloji konsültasyonu önerilir.' if prediction_label == 1 else '✅ Normal bulgular. Rutin kontrollerin devamı önerilir.'}
    
    --------------------------------------------------
    Raporu Oluşturan: Dr. AI - Asistan
    """
    return report

from fpdf import FPDF

def create_pdf_report(report_text):
    """
    Creates a PDF file from the report text.
    Returns bytes.
    """
    def clean_tr(text):
        replacements = {
            'ğ': 'g', 'Ğ': 'G', 'ş': 's', 'Ş': 'S', 'ı': 'i', 'İ': 'I',
            'ç': 'c', 'Ç': 'C', 'ö': 'o', 'Ö': 'O', 'ü': 'u', 'Ü': 'U',
            '✅': '[OK]', '⚠️': '[!]', '🧠': '', '🏥': '', '📄': '', '📥': '', '🔍': '', '📊': '', '🧪': '', '👨‍⚕️': ''
        }
        for char, replacement in replacements.items():
            text = text.replace(char, replacement)
        
        # Final safety for any other unhandled chars
        return text.encode('latin-1', 'ignore').decode('latin-1')

    class PDF(FPDF):
        def header(self):
            self.set_font('Arial', 'B', 15)
            title = 'TIBBI GORUNTULEME VE YZ ANALIZ RAPORU' # Manually fixed to be safe or use clean_tr
            # Let's use the explicit cleaning for consistency if we wanted to keep original string, 
            # but manually fixing the string literal here is safer and cleaner for the header.
            # However, to be 100% sure we match the user's expectation of "Turkish", we can use clean_tr on the Turkish string.
            title = "TIBBİ GÖRÜNTÜLEME VE YZ ANALİZ RAPORU"
            self.cell(0, 10, clean_tr(title), 0, 1, 'C')
            self.ln(10)

    pdf = PDF()
    pdf.add_page()
    
    pdf.set_font("Arial", size=11)
    
    clean_text = clean_tr(report_text)
        
    for line in clean_text.split('\n'):
        pdf.multi_cell(0, 10, txt=line)
        
    return pdf.output(dest='S').encode('latin-1')

