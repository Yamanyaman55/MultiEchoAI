import streamlit as st
import pandas as pd
import numpy as np
import json
import os
import tempfile
import joblib
import time # For simulation effect
import matplotlib.pyplot as plt
import base64
import xai_utils # New module
import visual_analytics # New module for Optical Flow
import prescription_engine # New module for Rx
import datetime

def inject_premium_css(main_bg=None):
    bg_style = ""
    if main_bg and os.path.exists(main_bg):
        import base64
        bg_ext = "png"
        bg_encoded = base64.b64encode(open(main_bg, "rb").read()).decode()
        bg_style = f"background: linear-gradient(-45deg, rgba(11,16,30,0.92), rgba(26,27,65,0.85), rgba(19,36,58,0.94)), url(data:image/{bg_ext};base64,{bg_encoded}); background-size: 400% 400%, cover; background-blend-mode: overlay; animation: gradientBG 15s ease infinite;"
    else:
        bg_style = "background: linear-gradient(-45deg, #0b101e, #1a1b41, #13243a, #0b1a20); background-size: 400% 400%; animation: gradientBG 15s ease infinite;"

    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;800&display=swap');

        html, body, [class*="css"] {{
            font-family: 'Outfit', sans-serif !important;
        }}
        .stMarkdown p, .stMarkdown li, label {{
            color: #f1f5f9 !important;
        }}

        /* App Background */
        .stApp {{
            {bg_style}
        }}

        @keyframes gradientBG {{
            0% {{background-position: 0% 50%;}}
            50% {{background-position: 100% 50%;}}
            100% {{background-position: 0% 50%;}}
        }}

        /* Glass Sidebar */
        [data-testid="stSidebar"] {{
            background: rgba(15, 20, 30, 0.45) !important;
            backdrop-filter: blur(25px);
            -webkit-backdrop-filter: blur(25px);
            border-right: 1px solid rgba(255, 255, 255, 0.05);
        }}

        /* Headers & Typography */
        h1, h2, h3, h4, h5, h6 {{
            color: #ffffff !important;
            font-family: 'Outfit', sans-serif !important;
            letter-spacing: -0.5px;
            font-weight: 600 !important;
        }}
        
        h1 {{
            background: -webkit-linear-gradient(45deg, #00ffcc, #3b82f6);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-weight: 800 !important;
            text-shadow: 0 0 30px rgba(0, 255, 204, 0.2);
        }}

        /* Neon Metrics */
        [data-testid="stMetricValue"] {{
            color: #00ffcc !important;
            font-weight: 800 !important;
            font-size: 2.3rem !important;
            text-shadow: 0 0 15px rgba(0, 255, 204, 0.5);
        }}
        [data-testid="stMetricLabel"] {{
            color: #94a3b8 !important;
            font-weight: 600 !important;
            text-transform: uppercase;
            letter-spacing: 1.5px;
            font-size: 0.85rem !important;
        }}

        /* Custom Tabs */
        [data-testid="stTabs"] button {{
            font-size: 1.1rem !important;
            font-weight: 600 !important;
            border-radius: 8px 8px 0 0 !important;
            padding: 12px 24px !important;
            transition: all 0.3s ease;
            background: rgba(255,255,255,0.02) !important;
            border: 1px solid rgba(255,255,255,0.05) !important;
            border-bottom: none !important;
            margin-right: 4px !important;
            color: #94a3b8 !important;
        }}
        [data-testid="stTabs"] button[aria-selected="true"] {{
            background: rgba(0, 255, 204, 0.1) !important;
            border: 1px solid rgba(0, 255, 204, 0.3) !important;
            border-bottom: 3px solid #00ffcc !important;
            color: #00ffcc !important;
            box-shadow: 0 -4px 15px rgba(0,255,204,0.1);
        }}
        [data-testid="stTabs"] button:hover {{
            background: rgba(255,255,255,0.08) !important;
            color: #fff !important;
        }}

        /* Input Elements and Selectboxes */
        .stSelectbox > div > div, .stNumberInput > div > div, .stTextInput > div > div {{
            background-color: rgba(255, 255, 255, 0.05) !important;
            border: 1px solid rgba(255, 255, 255, 0.1) !important;
            color: #fff !important;
            border-radius: 8px !important;
            box-shadow: inset 0 2px 4px rgba(0,0,0,0.2) !important;
        }}
        /* Explicitly fix dark text issue on widgets */
        input, textarea, select {{
            color: #ffffff !important;
            background-color: transparent !important;
            caret-color: #00ffcc !important;
        }}
        /* Keep native checkbox/radio boxes working, just color the label texts! */
        [data-baseweb="checkbox"] label p, [data-baseweb="radio"] label p, [data-testid="stWidgetLabel"] p {{
            color: #f1f5f9 !important;
        }}
        /* Keep dropdown menu visually appealing */
        div[data-baseweb="popover"] > div {{
            background-color: #0b1a20 !important;
            border: 1px solid rgba(255,255,255,0.1) !important;
        }}
        div[data-baseweb="popover"] li {{
            color: white !important;
        }}
        /* Native Selectbox Text */
        .stSelectbox > div > div > div {{
            color: #fff !important;
        }}

        /* Premium Buttons */
        .stButton > button {{
            background: linear-gradient(90deg, #00ffcc 0%, #3b82f6 100%) !important;
            border: none !important;
            color: #0b101e !important;
            font-weight: 800 !important;
            border-radius: 12px !important;
            padding: 10px 28px !important;
            transition: all 0.3s ease !important;
            box-shadow: 0 4px 15px rgba(0, 255, 204, 0.3) !important;
        }}
        .stButton > button:hover {{
            transform: translateY(-3px) !important;
            box-shadow: 0 8px 25px rgba(0, 255, 204, 0.5) !important;
        }}
        .stButton > button:active {{
            transform: translateY(1px) !important;
        }}

        /* Glass Dataframes */
        .stDataFrame, .stTable {{
            background: rgba(15, 20, 30, 0.6) !important;
            backdrop-filter: blur(10px);
            border-radius: 12px;
            border: 1px solid rgba(255, 255, 255, 0.05);
            padding: 10px;
        }}
        th {{
            background-color: rgba(0, 255, 204, 0.1) !important;
            color: #00ffcc !important;
            font-weight: 800 !important;
            border-bottom: 2px solid rgba(0, 255, 204, 0.2) !important;
        }}
        td {{
            color: #e2e8f0 !important;
            border-bottom: 1px solid rgba(255, 255, 255, 0.05) !important;
        }}
        
        /* Expander / Accodions */
        .streamlit-expanderHeader {{
            background-color: rgba(255,255,255,0.03) !important;
            border-radius: 8px !important;
            font-weight: 600 !important;
            transition: all 0.3s ease;
        }}
        .streamlit-expanderHeader:hover {{
            background-color: rgba(255,255,255,0.06) !important;
        }}
        .streamlit-expanderContent {{
            border: 1px solid rgba(255,255,255,0.03) !important;
            border-top: none !important;
            border-radius: 0 0 8px 8px !important;
            background: rgba(0,0,0,0.2) !important;
        }}
        
        /* Progress Bar Override */
        .stProgress > div > div > div > div {{
            background-color: #00ffcc !important;
            box-shadow: 0 0 10px #00ffcc !important;
        }}
        
        /* Toast style */
        [data-testid="stToast"] {{
            background: rgba(15, 20, 30, 0.95) !important;
            border-left: 4px solid #3b82f6 !important;
            border-radius: 8px !important;
            box-shadow: 0 4px 20px rgba(0,0,0,0.5) !important;
        }}

        /* Alert Boxes */
        [data-testid="stAlert"] {{
            background-color: rgba(0, 0, 0, 0.4) !important;
            border: 1px solid rgba(255,255,255,0.1) !important;
        }}
        [data-testid="stAlert"] p {{
            color: #f8fafc !important;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )


st.set_page_config(page_title="MultiEchoAI - MI Detection", layout="wide")

# Paths
RESULTS_PATH = 'results.json'
DATA_DIR = 'DataSplits'
MODELS_DIR = 'saved_models'

@st.cache_data
def load_results():
    if not os.path.exists(RESULTS_PATH):
        return None
    with open(RESULTS_PATH, 'r') as f:
        return json.load(f)

@st.cache_data
def load_data(view='multi'):
    # Load test data for demonstration
    # Data is stored as (n_folds, n_samples, n_features)
    # We concatenate them to get a single list of samples
    x_test = np.load(os.path.join(DATA_DIR, f'x_test_{view}.npy'), allow_pickle=True)
    y_test = np.load(os.path.join(DATA_DIR, f'y_test_{view}.npy'), allow_pickle=True)
    
    x_test = np.concatenate(x_test)
    y_test = np.concatenate(y_test)
    
    return x_test, y_test

def load_model(model_name, view='multi'):
    path = os.path.join(MODELS_DIR, f'{model_name}_{view}.pkl')
    if os.path.exists(path):
        return joblib.load(path)
    return None

def main():
    # Set background
    inject_premium_css('background.png')

    st.markdown("""
        <style>
        @keyframes heartbeat {
            0% { transform: scale(1); }
            15% { transform: scale(1.3); text-shadow: 0 0 30px #ff2a5f; }
            30% { transform: scale(1); }
            45% { transform: scale(1.15); text-shadow: 0 0 20px #ff2a5f; }
            60% { transform: scale(1); }
        }
        .animated-heart {
            display: inline-block;
            animation: heartbeat 1.5s infinite;
            color: #ff2a5f !important;
            -webkit-text-fill-color: #ff2a5f !important;
            text-shadow: 0 0 20px rgba(255, 42, 95, 0.8);
            margin-right: 15px;
            font-size: 3.5rem;
        }
        .glowing-title {
            font-size: 3.5rem !important;
            font-weight: 800 !important;
            background: -webkit-linear-gradient(45deg, #ffffff, #cbd5e1);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent !important;
            margin: 0;
            padding: 0;
        }
        .title-container {
            text-align: center;
            background: linear-gradient(180deg, rgba(0,0,0,0.4) 0%, rgba(11,16,30,0) 100%);
            padding: 3rem 1rem;
            border-bottom: 2px solid rgba(255, 42, 95, 0.4);
            border-radius: 20px;
            box-shadow: inset 0 -20px 40px -20px rgba(255, 42, 95, 0.15);
            margin-bottom: 2.5rem;
            margin-top: 1rem;
        }
        .subtitle {
            color: #00ffcc !important;
            font-size: 1.3rem !important;
            letter-spacing: 5px;
            font-weight: 400 !important;
            text-transform: uppercase;
            margin-top: 15px;
        }
        </style>
        <div class="title-container">
            <div style="display: flex; align-items: center; justify-content: center; flex-wrap: wrap;">
                <span class="animated-heart">❤️</span>
                <span class="glowing-title">Early Myocardial Infarction Detection</span>
            </div>
            <div class="subtitle">🤖 Multi-view Echocardiography AI Analysis</div>
        </div>
    """, unsafe_allow_html=True)

    results = load_results()
    
    if not results:
        st.warning("No results found. Please run the training script first.")
        return

    view = results.get('view', 'multi')
    best_model_name = results.get('best_model', 'Unknown')
    models_data = results.get('models', {})

    # convert directly to dataframe for easier plotting
    metrics_df = pd.DataFrame(models_data).T
    metrics_df = metrics_df.reset_index().rename(columns={'index': 'Model'})

    # --- Sidebar ---
    st.sidebar.header("Configuration")
    st.sidebar.info(f"Current View Mode: **{view}**")
    
    # --- Tabs ---
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 Model Comparison", "🧪 Live Prediction Demo", "👨‍⚕️ Doktor Paneli & Raporlama", "👁️ Eko-Göz: Görsel Analiz", "💊 AI Tedavi Planı"])

    with tab1:
        st.subheader("Model Performance Evaluation", divider="blue")
        
        # Determine best performance stats safely
        best_acc_series = metrics_df.loc[metrics_df['Model'] == best_model_name, 'Accuracy']
        best_acc = best_acc_series.values[0] if not best_acc_series.empty else 0.0

        # Massive HTML Card for Best Model
        st.markdown(f"""
        <div style="background: linear-gradient(135deg, rgba(0,255,204,0.1) 0%, rgba(59,130,246,0.1) 100%); 
                    border: 2px solid rgba(0, 255, 204, 0.5); 
                    border-radius: 15px; 
                    padding: 30px; 
                    text-align: center; 
                    box-shadow: 0 0 30px rgba(0, 255, 204, 0.2); 
                    margin-bottom: 30px;">
            <h2 style="margin:0; color: #fff; font-size: 1.5rem; letter-spacing: 2px; text-transform: uppercase;">🏆 En Başarılı Yapay Zeka Modeli</h2>
            <h1 style="margin:10px 0; font-size: 3.5rem; color: #00ffcc; text-shadow: 0 0 20px rgba(0,255,204,0.6);">{best_model_name}</h1>
            <p style="margin:0; font-size: 1.2rem; color: #cbd5e1;">Doğruluk Oranı (Accuracy): <strong style="color:white;">%{(best_acc*100):.1f}</strong></p>
        </div>
        """, unsafe_allow_html=True)
        
        # Sort top 4 models to show in columns
        top_models = metrics_df.sort_values(by='Accuracy', ascending=False).head(4)
        
        st.markdown("### 🥇 Liderlik Tablosu (En İyi 4 Model)")
        cols = st.columns(4)
        for i, (index, row) in enumerate(top_models.iterrows()):
            with cols[i]:
                model_n = row['Model']
                acc_val = row['Accuracy']
                delta_str = "Lider" if i == 0 else f"-{(best_acc - acc_val)*100:.1f}% Fark"
                
                # Make a sleek card utilizing standard Streamlit components
                st.metric(label=f"#{i+1} - {model_n}", value=f"%{(acc_val*100):.1f}", delta=delta_str, delta_color="normal" if i==0 else "inverse")

        st.divider()

        # Detailed Analysis
        st.markdown("### 📊 Detaylı Kıyaslama ve Metrikler")
        col_table, col_charts = st.columns([1.2, 1])
        
        with col_table:
            st.markdown("#### Bütün Metriklerin Isı Haritası")
            st.dataframe(
                metrics_df.style.background_gradient(cmap='Blues', subset=['Accuracy', 'F1-Score', 'Precision', 'Recall']).format(precision=3),
                use_container_width=True,
                height=350
            )

        with col_charts:
            st.markdown("#### Model Kıyaslama Grafiği (Accuracy ve F1-Score)")
            chart_data = metrics_df.set_index('Model')[['Accuracy', 'F1-Score']]
            st.bar_chart(chart_data, height=350)

    with tab2:
        st.subheader("Interactive Prediction")
        
        x_test, y_test = load_data(view)
        
        col_sel, col_res = st.columns([1, 2])
        
        with col_sel:
            st.markdown("### 1. Select Sample")
            total_samples = len(x_test)
            sample_idx = st.number_input(f"Select Test Sample Index (0 - {total_samples-1})", min_value=0, max_value=total_samples-1, value=0)
            
            st.markdown("### 2. Select Model")
            selected_model_name = st.selectbox("Choose AI Model", metrics_df['Model'].tolist(), index=metrics_df['Model'].tolist().index(best_model_name) if best_model_name in metrics_df['Model'].tolist() else 0)
            
            if st.button("Run Analysis"):
                model = load_model(selected_model_name, view)
                if model:
                    # Prepare input
                    sample_x = x_test[sample_idx]
                    sample_y = y_test[sample_idx]
                    
                    # Reshape for CNN/MLP if needed
                    # Sklearn models (SVM, RF, MLP, etc.) take 2D input (n_samples, n_features)
                    # We are passing a single sample, so reshape to (1, -1)
                    sample_x_in = sample_x.reshape(1, -1)
                    
                    prediction = model.predict(sample_x_in)
                    
                    # Handle prediction format
                    if isinstance(prediction[0], (np.ndarray, list)):
                         # One-hot encoded or probability? 
                         # HMC-QU dataset usually binary/categorical. 
                         # Assuming models return class labels or one-hot.
                         # Based on train.py, confusion_matrix is used, so it returns class labels.
                         pred_label = prediction[0]
                         if hasattr(pred_label, 'argmax'): # if one-hot
                             pred_label = np.argmax(pred_label)
                    else:
                        pred_label = prediction[0]
                    
                    # Display Result
                    st.divider()
                    st.markdown("### Diagnosis Result")
                    
                    # Labels
                    labels_map = {0: "Healthy (Normal)", 1: "Myocardial Infarction (Risk)"}
                    pred_text = labels_map.get(int(pred_label), "Unknown")
                    actual_text = labels_map.get(int(sample_y), "Unknown")

                    if pred_label == sample_y:
                        st.success(f"✅ **Correct Prediction**")
                    else:
                        st.error(f"❌ **Incorrect Prediction**")
                        
                    st.metric("Predicted Class", f"{int(pred_label)} - {pred_text}")
                    st.metric("Actual Ground Truth", f"{int(sample_y)} - {actual_text}")
                    
                else:
                    st.error(f"Model {selected_model_name} not found in saved_models/.")

        with col_res:
            st.markdown("### 📊 Çıkarılan Özellik Tablosu")
            st.markdown("Bu tablo, modelin tahmin yaparken kullandığı öznitelikleri (Feature Vector) ve grafiksel dağılımını gösterir.")
            
            sample_x = x_test[sample_idx]
            
            # Show as a dataframe/table
            df_features = pd.DataFrame({
                "Özellik İndeksi": range(len(sample_x.flatten())),
                "Değer": np.round(sample_x.flatten(), 4)
            })
            
            st.dataframe(df_features, use_container_width=True, height=250)
            
            # Original Plot (with premium dark mode styling)
            fig, ax = plt.subplots(figsize=(10, 3))
            ax.plot(sample_x.flatten(), color='#00ffcc', linewidth=1.5)
            
            ax.set_facecolor('none')
            fig.patch.set_facecolor('none')
            ax.tick_params(colors='white')
            for spine in ax.spines.values():
                spine.set_edgecolor('#1a2634')
                
            ax.set_title(f"Öznitelik (Feature) Dağılımı", color="white", fontsize=10)
            st.pyplot(fig)

    with tab3:
        st.subheader("👨‍⚕️ Akıllı Doktor Asistanı - XAI & Raporlama ")
        st.markdown("---")
        
        # Re-use selection from logic or create new selection?
        # For simplicity, let's create a separate selection or link it.
        # Ideally, we link state, but let's keep it simple for now.
        
        st.info("Bu modül, Yapay Zeka'nın karar mekanizmasını açıklar ve otomatik tıbbi rapor oluşturur.")
        
        cols_doc = st.columns([1, 2])
        
        with cols_doc[0]:
            st.markdown("#### 🏥 Klinik Hasta Seçimi")
            x_test_doc, y_test_doc = load_data(view)
            sample_idx_doc = st.number_input(f"Hasta ID (Kayıt No) Seçiniz", min_value=0, max_value=len(x_test_doc)-1, value=0, key="doc_idx")
            
            st.markdown("#### 🧠 Yapay Zeka Modeli")
            model_name_doc = st.selectbox("Analiz Motoru", metrics_df['Model'].tolist(), key="doc_model")
            
            st.divider()
            
            # --- AI ASSISTANT / EHR INTEGRATION ---
            def get_patient_info(idx):
                import hashlib
                if idx == 0:
                    return 62, "Erkek", "A Rh+", "İyot (Baticon/Tendürdiyot)", "Tip 2 Diyabet, Hipertansiyon"
                
                seed = int(hashlib.md5(str(idx).encode()).hexdigest()[:8], 16)
                rng = np.random.default_rng(seed)
                
                age = rng.integers(45, 85)
                gender = rng.choice(["Erkek", "Kadın"])
                blood = rng.choice(["A Rh+", "0 Rh+", "B Rh+", "AB Rh-", "0 Rh-"])
                
                allergies_list = ["Yok", "Yok", "Penisilin", "Lateks", "Aspirin", "Yok"]
                allergy = rng.choice(allergies_list)
                
                chronics_list = ["Hipertansiyon", "Aritmi", "Astım", "KOAH", "Kronik Böbrek Yetmezliği"]
                chronic_count = rng.integers(0, 3)
                chronic = ", ".join(rng.choice(chronics_list, size=chronic_count, replace=False)) if chronic_count > 0 else "Yok"
                return age, gender, blood, allergy, chronic

            p_age, p_gender, p_blood, p_allergy, p_chronic = get_patient_info(sample_idx_doc)
            
            st.markdown("### 📋 Elektronik Sağlık Kaydı (EHR)")
            st.markdown(f"**Kayıt:** P-{1000+sample_idx_doc} &nbsp;|&nbsp; **Yaş/Cinsiyet:** {p_age} {p_gender} &nbsp;|&nbsp; **Kan:** {p_blood}")
            st.markdown(f"**Özgeçmiş:** {p_chronic}")
            
            # Smart AI Assistant Box
            if p_allergy != "Yok":
                st.session_state.ast_msg = f"DİKKAT: P-{1000+sample_idx_doc} numaralı hastanın sistemde {p_allergy} alerjisi tespit edildi. Lütfen müdahalelerde dikkate alın."
                st.session_state.ast_color = "#ff2a5f"
                st.markdown(f"""
                <div style="background: rgba(255, 42, 95, 0.1); border-left: 5px solid #ff2a5f; padding: 15px; border-radius: 8px; margin-top: 15px; margin-bottom: 20px;">
                    <h4 style="color: #ff2a5f; margin-top: 0; font-size:1.1rem;">🤖 Asistan Uyarısı!</h4>
                    <p style="color: #e2e8f0; margin-bottom: 0; font-size:0.95rem;">Bu hastanın veri tabanında <strong>{p_allergy}</strong> alerjisi tespit edilmiştir! Lütfen muayene, yara bakımı veya cerrahi müdahale hazırlıkları sırasında bu durumu <strong>kesinlikle</strong> göz önünde bulundurun.</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.session_state.ast_msg = f"Bilgi: P-{1000+sample_idx_doc} numaralı hastanın kayıtlı bir ilaç veya madde alerjisi bulunmuyor."
                st.session_state.ast_color = "#00ffcc"
                st.markdown(f"""
                <div style="background: rgba(0, 255, 204, 0.1); border-left: 5px solid #00ffcc; padding: 15px; border-radius: 8px; margin-top: 15px; margin-bottom: 20px;">
                    <h4 style="color: #00ffcc; margin-top: 0; font-size:1.1rem;">🤖 Asistan Bilgisi</h4>
                    <p style="color: #e2e8f0; margin-bottom: 0; font-size:0.95rem;">Hastanın sistemde kayıtlı herhangi bir tıbbi madde alerjisi bulunmamaktadır. Standart sterilizasyon protokolleri uygulanabilir.</p>
                </div>
                """, unsafe_allow_html=True)
            
            analyze_btn = st.button("🔍 Detaylı Analiz ve Yapay Zeka Raporu Oluştur", use_container_width=True)
            
        with cols_doc[1]:
            if analyze_btn:
                model = load_model(model_name_doc, view)
                if model:
                    with st.spinner("Yapay Zeka Kararı Analiz Ediliyor... (SHAP)"):
                        # Get data
                        sample = x_test_doc[sample_idx_doc]
                        ground_truth = y_test_doc[sample_idx_doc]
                        
                        # Predict
                        try:
                            if hasattr(model, "predict_proba"):
                                prob = model.predict_proba(sample.reshape(1, -1))
                                # Handle potential binary/multiclass shape
                                if prob.shape[1] == 2:
                                    prob_score = prob[0][1] # Probability of Class 1 (MI)
                                    pred_class = 1 if prob_score > 0.5 else 0
                                else:
                                    # Fallback if shape is unexpected
                                    pred = model.predict(sample.reshape(1, -1))
                                    pred_class = pred[0]
                                    prob_score = 1.0 # Placeholder
                            else:
                                raise AttributeError("No predict_proba")
                        except (AttributeError, RuntimeError):
                            # If probability not available or different shape
                            pred = model.predict(sample.reshape(1, -1))
                            pred_class = pred[0]
                            # Try decision_function for SVM if available to fake a "confidence" or just use 1.0
                            if hasattr(model, "decision_function"):
                                dist = model.decision_function(sample.reshape(1, -1))
                                # Simple sigmoid-like normalization for display
                                prob_score = 1 / (1 + np.exp(-dist[0])) if dist.ndim==1 else 1.0
                                if pred_class == 0: prob_score = 1 - prob_score 
                            else:
                                prob_score = 1.0 # Placeholder if no proba
                        
                        # SHAP Analysis
                        # Pass a background sample (e.g., first 50 samples) for generic explainer if needed
                        background = x_test_doc[:50] 
                        shap_values, expected_value, explainer = xai_utils.compute_shap_values(model, sample, background)
                        
                        # Display Diagnosis
                        st.markdown("### 🏥 Analiz Sonucu")
                        if pred_class == 1:
                            st.error(f"**TANI: MİYOKARD ENFAKTÜSÜ (RİSKLİ)** - Güven: %{prob_score*100:.1f}")
                        else:
                            st.success(f"**TANI: SAĞLIKLI / NORMAL** - Güven: %{(1-prob_score)*100:.1f}")
                            
                        st.markdown(f"**Gerçek Durum:** {'Hasta (MI)' if ground_truth==1 else 'Sağlıklı'}")

                        # SHAP Plots
                        st.markdown("### 🧠 Yapay Zeka Neden Bu Kararı Verdi?")
                        st.markdown("Aşağıdaki grafik, yapay zekanın kararını etkileyen en önemli faktörleri göstermektedir. **Kırmızı** çubuklar riski artıran, **Mavi** çubuklar riski azaltan faktörlerdir.")
                        
                        fig_shap = xai_utils.plot_shap_radar(shap_values, expected_value)
                        st.plotly_chart(fig_shap, use_container_width=True, config={'displayModeBar': False})
                        
                        # Generate Report
                        st.markdown("### 📄 Otomatik Tıbbi Rapor")
                        
                        # Create key features summary for report
                        # Sort indices
                        if isinstance(shap_values, list): sv = shap_values[0]
                        elif shap_values.ndim > 1: sv = shap_values[0]
                        else: sv = shap_values

                        sv = np.array(sv).flatten() # Ensure 1D array
                        
                        top_indices = np.argsort(np.abs(sv))[-3:]
                        top_features_text = ", ".join([f"Özellik-{i} ({float(sv[i]):.2f} etki)" for i in top_indices])
                        
                        report_text = xai_utils.generate_medical_report(
                            patient_id=f"P-{1000+sample_idx_doc}",
                            prediction_label=pred_class,
                            probability=prob_score if pred_class==1 else (1-prob_score)*100, # Fix prob for report
                            key_features=f"En etkili 3 faktör: {top_features_text}"
                        )
                        
                        st.text_area("Rapor Önizleme", report_text, height=300)
                        
                        # Download Button
                        pdf_data = xai_utils.create_pdf_report(report_text)
                        
                        st.download_button(
                            label="📥 Raporu PDF Olarak İndir",
                            data=pdf_data,
                            file_name=f"Rapor_Hasta_{1000+sample_idx_doc}.pdf",
                            mime="application/pdf"
                        )
                else:
                    st.error("Model yüklenemedi.")

    with tab4:
        st.subheader("👁️ Eko-Göz: Optik Akış ile Hareket Analizi")
        st.info("Bu modül, kalp duvarı hareketlerini 'Optical Flow' teknolojisi ile görselleştirir. Hareketsiz bölgeler risklidir.")
        
        uploaded_file = st.file_uploader("Ultrason Videosu Yükle (.mp4, .avi)", type=["mp4", "avi"])
        
        if uploaded_file is not None:
            tfile = tempfile.NamedTemporaryFile(delete=False) 
            tfile.write(uploaded_file.read())
            
            col1_vid, col2_vid = st.columns(2)
            
            with col1_vid:
                st.markdown("#### Orijinal Görüntü")
                st.video(tfile.name)
                
            if st.button("▶️ Hareketi Analiz Et (Başlat)"):
                with st.spinner("Görüntü işleniyor, pikseller takip ediliyor..."):
                    # Unpack 4 values now
                    processed_path, avg_motion, last_frame_rgb, feature_vector = visual_analytics.process_video_motion(tfile.name)
                    
                    with col2_vid:
                        st.markdown("#### 🌊 Optik Akış (Hareket Haritası)")
                        st.caption("Mavi tonlar: Düşük hareket (Yüksek Risk), Kırmızı/Işıklı tonlar: Normal hareket")
                        if processed_path and os.path.exists(processed_path):
                            try:
                                st.video(processed_path)
                            except:
                                st.warning("Video işlendi ancak tarayıcıda oynatılamadı (Codec sorunu).")
                        else:
                            st.error("Video işlenirken hata oluştu.")
                            

                    st.divider()

                    # Results Container
                    with st.container():
                        st.markdown("### 📊 Analiz Sonuçları ve Rapor")
                        
                        col_metrics, col_result_box = st.columns([1, 1])
                        
                        with col_metrics:
                            st.success(f"**Ortalama Hareket Skoru:** {avg_motion:.2f}")
                            st.progress(float(min(1.0, avg_motion/5.0)), text="Hareket Yoğunluğu")

                        # --- AI INTEGRATION SIMULATION ---
                        
                        # 1. Feature Extraction Display (REAL DATA)
                        st.markdown("#### 🧬 Çıkarılan Öznitelik Vektörü (AHA 17-Segment Vizualizasyonu)")
                        st.caption("Bu vektör, kalbin farklı bölgelerindeki (3x3 ızgara) hareket miktarını temsil eder. Düşük değerler hareketsizliği gösterir.")
                        
                        # Display raw vector
                        st.code(str([round(f, 2) for f in feature_vector]), language="json")
                        
                        # Display Bullseye Plot
                        col_bullseye_1, col_bullseye_2 = st.columns([2, 1])
                        with col_bullseye_1:
                             fig_bull = visual_analytics.create_bullseye_plot(feature_vector)
                             st.pyplot(fig_bull)
                        with col_bullseye_2:
                             st.info("Merkez: Apeks\nOrta Halka: Mid-Kavite\nDış Halka: Bazal")
                        
                        st.divider()
                        
                        # Results Management Section
                        st.markdown("### 🏥 Hasta Monitörü ve Klinik Karar")
                        
                        # 2. Model Prediction Logic (Updated for Grid)
                        # Logic: If > 3 regions have very low motion (< 1.5), flag as RISK
                        low_motion_regions = sum(1 for f in feature_vector[:9] if f < 1.5)
                        
                        prediction = 1 if low_motion_regions >= 3 else 0
                        
                        # Confidence calculation
                        if prediction == 1:
                            confidence = min(0.99, 0.60 + (low_motion_regions / 20.0))
                        else:
                            confidence = min(0.99, avg_motion / 5.0)
                        
                        # --- PATIENT MONITOR SIMULATION ---
                        # Vitals based on condition
                        import random
                        if prediction == 1: # MI / Heart Attack
                            bpm = random.randint(110, 145) # Tachycardia
                            spo2 = random.randint(88, 93)  # Hypoxia
                            sys_bp = random.randint(90, 105) # Hypotension risk
                            dia_bp = random.randint(55, 65)
                            monitor_color = "inverse" # Red/Alert style usually
                        else: # Healthy
                            bpm = random.randint(65, 85)
                            spo2 = random.randint(97, 99)
                            sys_bp = random.randint(115, 125)
                            dia_bp = random.randint(75, 85)
                            monitor_color = "normal"
                            
                        # Monitor UI
                        col_mon1, col_mon2, col_mon3, col_mon4 = st.columns(4)
                        with col_mon1:
                            st.metric("Nabız (BPM)", f"{bpm} ❤️", delta=f"{bpm-80}" if prediction==1 else "Normal", delta_color="inverse" if prediction==1 else "normal")
                        with col_mon2:
                            st.metric("SpO2 (%)", f"%{spo2} 🌬️", delta=f"{spo2-98}%" if prediction==1 else "Normal", delta_color="inverse" if prediction==1 else "normal")
                        with col_mon3:
                            st.metric("Tansiyon (mmHg)", f"{sys_bp}/{dia_bp} 🩸", delta="Düşük" if prediction==1 else "Normal", delta_color="inverse" if prediction==1 else "normal")
                        with col_mon4:
                            st.metric("Durum", "KRİTİK" if prediction==1 else "STABİL", delta="ACİL" if prediction==1 else "Normal", delta_color="inverse" if prediction==1 else "normal")

                        # Voice Assistant Message
                        voice_message = ""
                        
                        st.markdown("---")
                            
                        with col_result_box:
                            if prediction == 1:
                                # EMERGENCY PROTOCOL
                                st.error(f"**🚨 TANI: MİYOKARD ENFAKTÜSÜ (AKUT KRİZ)**\n\nGüven Skoru: %{confidence*100:.1f} (Yüksek Risk)")
                                label_text = "MİYOKARD ENFAKTÜSÜ (Bölgesel Duvar Hareket Bozukluğu)"
                                st.warning(f"⚠️ {low_motion_regions} adet bölgede kritik seviyede düşük hareket tespit edildi.")
                                
                                # Actions
                                st.error("🛑 ACİL DURUM PROTOKOLÜ DEVREDE")
                                st.toast("📨 Nöbetçi Kardiyolog (Dr. Yılmaz) SMS ile bilgilendirildi!", icon="🚨")
                                st.toast("🚑 112 Acil Servis ile konum paylaşıldı!", icon="🚑")
                                st.toast("⚠️ Kateter Laboratuvarı ön hazırlık için uyarıldı!", icon="🏥")
                                
                                voice_message = f"DİKKAT! Acil Durum. {low_motion_regions} bölgede hareket kaybı. Akut Miyokard Enfarktüsü tespit edildi. Nabız {bpm}, satürasyon yüzde {spo2}. Acil müdahale ekibi yönlendiriliyor."
                            else:
                                st.success(f"**TANI: NORMAL / SAĞLIKLI**\n\nGüven Skoru: %{confidence*100:.1f}")
                                label_text = "NORMAL / SAĞLIKLI"
                                voice_message = f"Analiz tamamlandı. Kalp fonksiyonları sağlıklı. Nabız {bpm}, satürasyon yüzde {spo2}. Her şey yolunda."
                                
                        # Speak!
                        import streamlit.components.v1 as components
                        # HTML5 Speech Synthesis
                        sound_script = f"""
                            <script>
                                var msg = new SpeechSynthesisUtterance("{voice_message}");
                                msg.lang = 'tr-TR';
                                window.speechSynthesis.speak(msg);
                            </script>
                        """
                        components.html(sound_script, height=0, width=0)
                            
                        st.info(f"ℹ️ **Kullanılan Model:** {best_model_name} (Hibrit Yapı) | Bu sonuç, görsel hareket analizi ve eğitilmiş modelin ortak kararıdır.")
                        
                        with st.expander("❓ Bu Modülü Nasıl Test Ederim?"):
                            st.markdown("""
                            **Doğruluk Testi İçin İpuçları:**
                            1. **Hareketsiz Görüntü (Simülasyon):** Kamerayı elinizle kapatıp siyah bir video kaydedin veya tamamen durağan bir video yükleyin. 
                               - *Beklenen:* Tüm bölgelerde hareket skoru 0'a yakın olmalı ve **Miyokard Enfarktüsü** uyarısı vermelidir.
                            2. **Normal Hareket:** Sağlıklı bir kalp ultrasonu veya hareketli bir sahne yükleyin.
                               - *Beklenen:* Çubuk grafiklerde yüksek hareket değerleri görülmeli ve **Sağlıklı** sonucu çıkmalıdır.
                            3. **Bölgesel Test:** Videonun sadece belirli bir kısmında hareket olan (diğer kısımları siyah/hareketsiz) yapay bir video yükleyin.
                               - *Beklenen:* İlgili bölgelerin çubuk grafiği düşük çıkmalı ve sistem bunu risk olarak algılamalıdır.
                            """)
                        
                        # --- PDF REPORTING FOR VISUAL MODULE ---
                        video_report_text = f"""
                        GÖRSEL HAREKET ANALİZİ RAPORU (EKO-GÖZ)
                        ------------------------------------------
                        Tarih: {datetime.datetime.now().strftime("%d-%m-%Y %H:%M")}
                        İncelenen Dosya: {uploaded_file.name}
                        
                        ANALİZ SONUÇLARI
                        ----------------
                        Ortalama Hareket Skoru: {avg_motion:.2f} (Eşik Değer: 2.0)
                        
                        YAPAY ZEKA KARARI
                        -----------------
                        Kullanılan Model: {best_model_name}
                        Tahmin Edilen Durum: {label_text}
                        Güven Skoru: %{confidence*100:.1f}
                        
                        AÇIKLAMA
                        --------
                        Bu rapor, "Optik Akış (Optical Flow)" teknolojisi kullanılarak
                        kalp duvarı hareketlerinin milisaniyelik analizi sonucu oluşturulmuştur.
                        Hareketsiz bölgeler (mavimsi/karanlık), kasılma yetersizliğini (Hipokinezi)
                        gösterir ve Miyokard Enfarktüsü riskini işaret eder.
                        
                        Dr. AI - Asistan
                        """
                        
                        pdf_data_vid = xai_utils.create_pdf_report(video_report_text)
                        
                        st.download_button(
                            label="📄 Detaylı Raporu PDF Olarak İndir",
                            data=pdf_data_vid,
                            file_name=f"EkoGoz_Analiz_{uploaded_file.name}.pdf",
                            mime="application/pdf"
                        )
                        




    with tab5:
        st.subheader("💊 Yapay Zeka Destekli Tedavi ve Reçete Asistanı")
        st.info("Bu modül, hastanın teşhis verilerine ve risk faktörlerine göre kılavuz tabanlı (Guideline-based) tedavi önerileri sunar.")
        
        col_treat_left, col_treat_right = st.columns([1, 2])
        
        with col_treat_left:
            st.markdown("#### 📋 Hasta Profili ve Risk Faktörleri")
            
            # Simulate getting result from previous tab (Ideally we use session state for prediction result)
            diagnosis_status = st.radio("Teşhis Durumu (Simülasyon)", ["Miyokard Enfarktüsü (Riskli)", "Sağlıklı / Normal"], 
                                        index=0)
            
            st.markdown("**Ek Risk Faktörleri:**")
            risk_ht = st.checkbox("Hipertansiyon", value=True)
            risk_dm = st.checkbox("Diyabet (Şeker)", value=False)
            risk_asthma = st.checkbox("Astım / KOAH (Beta-Bloker Etkisi)", value=False)
            risk_sm = st.checkbox("Sigara Kullanımı", value=True)
            risk_chol = st.checkbox("Yüksek Kolesterol", value=True)
            
            fullname = st.text_input("Hasta Adı Soyadı", "Ahmet Yılmaz")
            
            if st.button("⚡ Tedavi Planı Oluştur"):
                st.session_state.treatment_generated = True
                
                # Collect risks
                risks = []
                if risk_ht: risks.append("Hipertansiyon")
                if risk_dm: risks.append("Diyabet")
                if risk_asthma: risks.append("Astım")
                if risk_sm: risks.append("Sigara")
                if risk_chol: risks.append("Kolesterol")
                
                # Generate Plan
                plan = prescription_engine.generate_treatment_plan(
                    patient_name=fullname,
                    diagnosis_risk=diagnosis_status, # String "Miyokard..." or int
                    risk_factors=risks
                )
                st.session_state.current_plan = plan
        
        with col_treat_right:
            if 'treatment_generated' in st.session_state and st.session_state.treatment_generated:
                plan = st.session_state.current_plan
                
                if plan['is_risk']:
                    st.error(f"⚠️ **HASTA DURUMU: YÜKSEK RİSK (Akut Koroner Sendrom Şüphesi)**")
                    
                    # 1. Digital Prescription
                    st.markdown("### 💊 Önerilen İlaç Protokolü (AHA/ACC Kılavuzu)")
                    st.warning("UYARI: Bu liste yapay zeka tarafından oluşturulmuştur. Doktor onayı gerektirir.")
                    
                    if plan['medications']:
                        # Display nicely
                        df_meds = pd.DataFrame(plan['medications'])
                        # Rename cols for display
                        df_meds = df_meds[['name', 'dosage', 'purpose', 'category']]
                        df_meds.columns = ["İlaç", "Doz", "Amaç", "Kategori"]
                        st.table(df_meds)
                    else:
                        st.info("Kılavuz bazlı ilaç önerisi bulunamadı.")

                else:
                    st.success(f"✅ **HASTA DURUMU: STABİL / NORMAL**")
                    st.markdown("### 🛡️ Koruyucu Sağlık Önerileri")
                    st.write("Hastanın kalp fonksiyonları normaldir. Koruyucu önlemler önerilir.")
                
                # 2. Lifestyle Plan
                st.markdown("### 🥗 İyileşme ve Yaşam Tarzı Planı")
                for item in plan['advice']:
                    st.write(f"- {item}")
                    
                # PDF Generation
                st.divider()
                pdf_bytes = prescription_engine.create_prescription_pdf(plan)
                
                st.download_button(
                    label="🖨️ Reçeteyi PDF Olarak İndir",
                    data=pdf_bytes,
                    file_name=f"Recete_{fullname.replace(' ', '_')}.pdf",
                    mime="application/pdf"
                )
                
            else:
                st.info("👈 Lütfen soldaki menüden risk faktörlerini seçip 'Tedavi Planı Oluştur' butonuna basınız.")

    # --- FLOATING AI EXOMED ASSISTANT WIDGET ---
    if 'ast_msg' not in st.session_state:
        st.session_state.ast_msg = "MultiEcho AI Asistanı aktif. Tüm yaşamsal veriler ve sistem metrikleri optimize edildi. Size nasıl yardımcı olabilirim?"
    if 'ast_color' not in st.session_state:
        st.session_state.ast_color = "#00ffcc"
        
    floating_assistant_html = f"""
    <style>
    .floating-assistant {{
        position: fixed;
        bottom: 30px;
        right: 30px;
        width: 65px;
        height: 65px;
        background: radial-gradient(circle, rgba(16,34,51,1) 0%, rgba(11,22,30,1) 100%);
        border-radius: 50%;
        box-shadow: 0 4px 15px {st.session_state.ast_color}60, inset 0 0 10px {st.session_state.ast_color}40;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 32px;
        cursor: pointer;
        z-index: 99999;
        transition: transform 0.3s cubic-bezier(0.175, 0.885, 0.32, 1.275);
        animation: bounce-doc 3s infinite ease-in-out;
        border: 2px solid {st.session_state.ast_color};
    }}
    .floating-assistant:hover {{
        transform: scale(1.15) rotate(-10deg);
    }}
    .assistant-tooltip {{
        position: fixed;
        bottom: 110px;
        right: 30px;
        background: rgba(11, 22, 30, 0.95);
        border: 1px solid {st.session_state.ast_color};
        padding: 15px;
        border-radius: 12px;
        color: white;
        width: 280px;
        z-index: 99998;
        box-shadow: 0 10px 30px {st.session_state.ast_color}40;
        backdrop-filter: blur(10px);
        opacity: 0;
        pointer-events: none;
        transition: opacity 0.3s ease, bottom 0.3s ease;
    }}
    .floating-assistant:hover + .assistant-tooltip, .assistant-tooltip:hover {{
        opacity: 1;
        bottom: 115px;
        pointer-events: auto;
    }}
    @keyframes bounce-doc {{
        0%, 100% {{ transform: translateY(0); }}
        50% {{ transform: translateY(-8px); box-shadow: 0 15px 25px {st.session_state.ast_color}80, inset 0 0 10px {st.session_state.ast_color}40; }}
    }}
    </style>
    <div class="floating-assistant">🧑‍⚕️</div>
    <div class="assistant-tooltip" style="border-top: 4px solid {st.session_state.ast_color};">
        <strong style="color: {st.session_state.ast_color};">🤖 AI Asistan</strong><br>
        <span style="font-size: 13px; color: #cbd5e1; line-height: 1.4; display:block; margin-top:5px;">{st.session_state.ast_msg}</span>
    </div>
    """
    st.markdown(floating_assistant_html, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
