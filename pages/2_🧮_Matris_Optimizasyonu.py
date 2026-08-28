import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go

st.set_page_config(page_title="Matris Optimizasyonu", page_icon="🧮", layout="wide")

st.markdown("## 🧮 Matris Tabanlı Kısıtsız Markowitz Modeli")
st.markdown("Açığa satışa izin veren ($w_i < 0$) analitik Lagrange çarpanları çözümü.")
st.markdown("---")

# =============================================================================
# 1. VERİ KONTROLÜ VE HAZIRLIĞI
# =============================================================================
veriler = st.session_state.get("stock_data", {})

if not veriler:
    st.warning("⚠️ Lütfen önce 1. sayfadan (Veri Çekme) hisse verilerini yükleyin.")
    st.stop()

valid_series = {}
for symbol, df in veriler.items():
    if df is not None and not df.empty and "Close" in df.columns:
        valid_series[symbol] = pd.to_numeric(df["Close"], errors="coerce").dropna()

prices = pd.DataFrame(valid_series).dropna(how="any")
symbols = list(prices.columns)

if len(prices) < 30 or len(symbols) < 2:
    st.error("❌ Optimizasyon için en az 2 hisse ve yeterli ortak tarihsel veri gerekiyor.")
    st.stop()

# =============================================================================
# 2. MATRİS PARAMETRELERİNİN HESAPLANMASI
# =============================================================================
islem_gunu = 252
getiriler = prices.pct_change(fill_method=None).dropna()

# Vektörler ve Matrisler
E_vec = getiriler.mean().values * islem_gunu
Sigma_mat = getiriler.cov().values * islem_gunu

try:
    Sigma_inv = np.linalg.inv(Sigma_mat)
except np.linalg.LinAlgError:
    st.error("❌ Kovaryans matrisi singüler (tersi alınamıyor). Farklı/daha az hisse seçmeyi deneyin.")
    st.stop()

ones = np.ones(len(symbols))

# Skaler Hesaplamaları (A, B, C, D)
A = float(E_vec.T @ Sigma_inv @ ones)
B = float(E_vec.T @ Sigma_inv @ E_vec)
C = float(ones.T @ Sigma_inv @ ones)
D = (B * C) - (A**2)

# =============================================================================
# 3. KULLANICI ARAYÜZÜ - MATRİS VE SKALER GÖSTERİMİ
# =============================================================================
st.markdown("### 🔢 Skaler Sabitler ve Ters Kovaryans Matrisi")

col1, col2, col3, col4 = st.columns(4)
col1.metric("A Skaleri", f"{A:.4f}")
col2.metric("B Skaleri", f"{B:.4f}")
col3.metric("C Skaleri", f"{C:.4f}")
col4.metric("D Skaleri", f"{D:.4f}")

with st.expander("🔎 Matris Detaylarını Göster", expanded=False):
    st.markdown("**Beklenen Getiri Vektörü (E):**")
    st.dataframe(pd.DataFrame({"Beklenen Getiri": E_vec}, index=symbols).T)
    
    st.markdown("**Orijinal Kovaryans Matrisi (Σ):**")
    st.dataframe(pd.DataFrame(Sigma_mat, index=symbols, columns=symbols))
    
    st.markdown("**Ters Kovaryans Matrisi (Σ⁻¹):**")
    st.dataframe(pd.DataFrame(Sigma_inv, index=symbols, columns=symbols))

st.markdown("---")

# =============================================================================
# 4. OPTİMUM PORTFÖY HESAPLAMALARI
# =============================================================================
st.markdown("### 🎯 Ağırlık Optimizasyonu")

# Minimum Varyans Portföyü
w_min_var = (Sigma_inv @ ones) / C
E_min_var = A / C
Risk_min_var = np.sqrt(1 / C)

c1, c2 = st.columns(2)

with c1:
    st.markdown("#### 🛡️ Minimum Varyans Portföyü")
    st.info(f"Beklenen Getiri: **%{E_min_var*100:.2f}** | Risk (Std. Sapma): **%{Risk_min_var*100:.2f}**")
    
    min_var_df = pd.DataFrame({
        "Hisse": symbols,
        "Ağırlık (%)": (w_min_var * 100).round(2)
    })
    st.dataframe(min_var_df, hide_index=True, use_container_width=True)

with c2:
    st.markdown("#### 🚀 Hedef Getiri Portföyü")
    hedef_getiri_pct = st.slider(
        "Hedef Yıllık Getiri (%)", 
        min_value=float((E_min_var*100) - 20), 
        max_value=float((E_min_var*100) + 100), 
        value=float((E_min_var*100) + 10),
        step=1.0
    )
    
    E_hedef = hedef_getiri_pct / 100
    
    # Lagrange Çarpanları
    lambda_1 = (C * E_hedef - A) / D
    lambda_2 = (B - A * E_hedef) / D
    
    # Optimum Ağırlıklar
    w_hedef = lambda_1 * (Sigma_inv @ E_vec) + lambda_2 * (Sigma_inv @ ones)
    Risk_hedef = np.sqrt((C * E_hedef**2 - 2 * A * E_hedef + B) / D)
    
    st.success(f"Hedef Getiri: **%{E_hedef*100:.2f}** | Gerekli Minimum Risk: **%{Risk_hedef*100:.2f}**")
    
    hedef_df = pd.DataFrame({
        "Hisse": symbols,
        "Ağırlık (%)": (w_hedef * 100).round(2)
    })
    st.dataframe(hedef_df, hide_index=True, use_container_width=True)

    if (w_hedef < 0).any():
        st.caption("📌 *Tablodaki negatif (-) değerler, ilgili hissede açığa satış (kısa pozisyon) yapılması gerektiğini gösterir.*")



# =============================================================================
# 5. MERTON HİPERBOLÜ VE TEĞET (OPTİMUM) PORTFÖY
# =============================================================================
st.markdown("---")
st.markdown("### 📈 Merton Hiperbolü ve Sermaye Piyasası Doğrusu (CML)")

rf_rate_pct = st.number_input("Risksiz Faiz Oranı (%)", min_value=0.0, max_value=100.0, value=40.0, step=1.0)
rf_rate = rf_rate_pct / 100

# 1. Teğet Portföyün Matris ile Analitik Çözümü (Maksimum Sharpe)
# Z = Σ^-1 * (E - Rf * 1)
Z = Sigma_inv @ (E_vec - rf_rate * ones)
w_teget = Z / np.sum(Z) # Ağırlıkların toplamını 1'e eşitliyoruz

E_teget = float(w_teget.T @ E_vec)
Risk_teget = np.sqrt(float(w_teget.T @ Sigma_mat @ w_teget))

c3, c4 = st.columns(2)
with c3:
    st.markdown("#### ⭐ Teğet Portföy (Maksimum Sharpe)")
    st.success(f"Getiri: **%{E_teget*100:.2f}** | Risk: **%{Risk_teget*100:.2f}**")
    teget_df = pd.DataFrame({"Hisse": symbols, "Ağırlık (%)": (w_teget * 100).round(2)})
    st.dataframe(teget_df, hide_index=True, use_container_width=True)

# 2. Merton Hiperbolü İçin Eğri Noktalarının Üretilmesi
E_min = E_min_var - 0.30 # Eğrinin rasyonel olmayan alt kolu
E_max = E_min_var + 0.80 # Eğrinin etkin üst kolu
E_range = np.linspace(E_min, E_max, 100)

# Varyans formülü: σ^2 = (C*E^2 - 2AE + B) / D
sigma_range = np.sqrt((C * E_range**2 - 2 * A * E_range + B) / D)

with c4:
    # 3. Plotly ile Görselleştirme
    fig = go.Figure()

    # Merton Hiperbolü
    fig.add_trace(go.Scatter(
        x=sigma_range * 100, 
        y=E_range * 100,
        mode='lines', 
        name='Merton Hiperbolü',
        line=dict(color='royalblue', width=3)
    ))

    # Risksiz Getiri Noktası (Y Ekseninde)
    fig.add_trace(go.Scatter(
        x=[0], 
        y=[rf_rate * 100],
        mode='markers', 
        name='Risksiz Faiz',
        marker=dict(color='green', size=10)
    ))

    # Teğet Portföy Noktası
    fig.add_trace(go.Scatter(
        x=[Risk_teget * 100], 
        y=[E_teget * 100],
        mode='markers', 
        name='Teğet Portföy',
        marker=dict(color='red', size=12, symbol='star')
    ))

    # Sermaye Piyasası Doğrusu (CML) - Teğet çizgisi uzantısı
    max_risk_plot = max(sigma_range) * 100
    cml_end_y = (rf_rate * 100) + ((E_teget * 100 - rf_rate * 100) / (Risk_teget * 100)) * max_risk_plot
    
    fig.add_trace(go.Scatter(
        x=[0, max_risk_plot], 
        y=[rf_rate * 100, cml_end_y],
        mode='lines', 
        name='Sermaye Piyasası Doğrusu',
        line=dict(color='green', dash='dash')
    ))

    fig.update_layout(
        xaxis_title="Risk (Standart Sapma) %", 
        yaxis_title="Beklenen Getiri %",
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
        margin=dict(l=0, r=0, t=30, b=0),
        height=400
    )
    st.plotly_chart(fig, use_container_width=True)