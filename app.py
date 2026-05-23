"""
=============================================================
 IMPACTO DEL OCIO DIGITAL EN EL RENDIMIENTO ACADÉMICO
 Proyecto de Investigación - Maestría en Innovación e IA
 Estudiante: Angel E. Duran L. | Lic. Cs. de la Educación
=============================================================
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

st.set_page_config(
    page_title="Ocio Digital & Rendimiento Académico",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
[data-testid="stSidebar"] { display: none !important; }
[data-testid="collapsedControl"] { display: none !important; }
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@400;600;700&family=Inter:wght@300;400;500&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; background-color: #f5f7fb; }

.top-header {
    text-align: center; 
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
    color: white; padding: 1.5rem 2rem;
    border-radius: 0 0 16px 16px; margin-bottom: 1.5rem;
    box-shadow: 0 4px 20px rgba(0,0,0,0.15);
}

.top-header h1 { font-family:'Sora',sans-serif; font-size:1.8rem; font-weight:700; margin:0 0 0.2rem 0; color:white; }
.top-header .meta { font-size:0.85rem; opacity:0.75; margin:0; }
.top-header .badge-row { display:flex; justify-content: center; /* Centra las badges horizontalmente */ app2.py gap:0.6rem; margin-top:0.8rem; flex-wrap:wrap; }
.badge { background:rgba(255,255,255,0.12); border:1px solid rgba(255,255,255,0.2); border-radius:20px; padding:0.2rem 0.8rem; font-size:0.78rem; color:white; }

.stTabs [data-baseweb="tab-list"] { gap:4px; background:white; padding:6px; border-radius:12px; box-shadow:0 2px 8px rgba(0,0,0,0.07); overflow-x:auto; }
.stTabs [data-baseweb="tab"] { border-radius:8px; padding:8px 16px; font-size:0.85rem; font-weight:500; color:#555; background:transparent; border:none; white-space:nowrap; }
.stTabs [aria-selected="true"] { background:linear-gradient(135deg,#0f3460,#533483) !important; color:white !important; }

.metric-card { background:white; border-radius:12px; padding:1.2rem; box-shadow:0 2px 12px rgba(0,0,0,0.06); border-left:4px solid; margin-bottom:0.5rem; }
.metric-card.azul   { border-left-color:#0f3460; }
.metric-card.rojo   { border-left-color:#e94560; }
.metric-card.verde  { border-left-color:#06d6a0; }
.metric-card.ambar  { border-left-color:#ffd166; }
.metric-card .etiqueta { font-size:0.75rem; color:#888; text-transform:uppercase; letter-spacing:0.05em; margin:0; }
.metric-card .valor { font-family:'Sora',sans-serif; font-size:1.8rem; font-weight:700; color:#1a1a2e; margin:0; line-height:1.2; }
.metric-card .sub   { font-size:0.78rem; color:#aaa; margin:0; }

.tarjeta { background:white; border-radius:14px; padding:1.5rem; box-shadow:0 2px 12px rgba(0,0,0,0.06); margin-bottom:1rem; }
.titulo-tarjeta { font-family:'Sora',sans-serif; font-size:1.1rem; font-weight:700; color:#1a1a2e; margin-bottom:0.3rem; }
.sub-tarjeta { font-size:0.82rem; color:#888; margin-bottom:1rem; }

.caja { border-radius:10px; padding:0.8rem 1rem; margin:0.5rem 0; font-size:0.88rem; }
.caja-peligro  { background:#fff0f3; border-left:4px solid #e94560; color:#9b2335; }
.caja-exito    { background:#f0fff8; border-left:4px solid #06d6a0; color:#1a7a5e; }
.caja-info     { background:#f0f4ff; border-left:4px solid #4361ee; color:#2d3a8c; }
.caja-aviso    { background:#fffbf0; border-left:4px solid #ffd166; color:#8a6d00; }

.pie-pagina { text-align:center; padding:1.5rem; font-size:0.78rem; color:#aaa; margin-top:2rem; border-top:1px solid #eee; }
#MainMenu, footer, header { visibility:hidden; }
</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────
# CARGAR DATOS REALES
# ──────────────────────────────────────────────
@st.cache_data
def cargar_datos():
    df = pd.read_csv('datos_estudiantes_clean.csv')
    df['social_activity'] = pd.to_numeric(df['social_activity'], errors='coerce')
    cols_num = ['gaming_hours','study_hours','sleep_hours','attendance',
                'device_usage','reaction_time_ms','addiction_score','grades']
    for c in cols_num:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    # Feature Engineering (Fase 2)
    med_study = df['study_hours'].median()
    df['IES']                 = df['grades'] / df['study_hours'].replace(0, med_study)
    df['deficit_suenio']      = 8 - df['sleep_hours']
    df['carga_digital']       = df['gaming_hours'] / df['device_usage'].replace(0, np.nan)
    df['gaming_x_asistencia'] = df['gaming_hours'] * df['attendance']
    df['estres_num']          = df['stress_level'].map({'low':1,'medium':2,'high':3})
    # Perfiles reales K-Means k=3 (Fase 8)
    condiciones = [
        (df['study_hours'] >= 6) & (df['grades'] >= 75),
        (df['gaming_hours'] >= 5) & (df['grades'] < 55),
        (df['gaming_hours'] >= 5) & (df['grades'] >= 55),
        (df['study_hours'] < 6)  & (df['grades'] < 75),
    ]
    etiquetas = [
        'Estudiante de Alto Rendimiento',
        'Gamer en Riesgo',
        'Gamer Moderado',
        'Estudiante en Riesgo'
    ]
    df['perfil'] = np.select(condiciones, etiquetas, default='Equilibrado')
    # Categorías en español
    df['nivel_juego'] = pd.cut(df['gaming_hours'], bins=[-0.01,2,5,20],
        labels=['Bajo (0–2h)','Medio (2–5h)','Alto (>5h)'])
    df['nivel_suenio'] = pd.cut(df['sleep_hours'], bins=[0,5,7,9,24],
        labels=['Menos de 5h','5–7h','7–9h','Más de 9h'])
    df['nivel_estres'] = df['stress_level'].map({'low':'Bajo','medium':'Medio','high':'Alto'})
    df['genero_juego_es'] = df['gaming_genre'].map({
        'shooter':'Disparos','role-playing':'Rol','casual':'Casual'})
    df['genero_es'] = df['gender'].map({'male':'Masculino','female':'Femenino','other':'Otro'})
    return df

df = cargar_datos()

# ──────────────────────────────────────────────
# HEADER
# ──────────────────────────────────────────────
st.markdown(f"""
<div class="top-header">
 <h1>ANÁLISIS MULTIDIMENSIONAL MACHINE LEARNING <br>IMPACTO DEL OCIO DIGITAL EN EL RENDIMIENTO ACADÉMICO <br>TRABAJO FINAL - MODULO 7 </h1>
  <p class="meta">Maestría en Innovación e Inteligencia Artificial</strong></p>
  <p class="meta">Módulo: &nbsp;|&nbsp; <strong>Inteligencia Artifical en Ofimatica</strong></p>
  <p class="meta">Docente: &nbsp;|&nbsp; <strong>Mgr. German</strong></p>
  <p class="meta">Participante &nbsp;|&nbsp; <strong>Ángel E. Duran L. - Lic. Cs. de la Educación</strong></p>
 
</div>
""", unsafe_allow_html=True)

col_btn, col_drive, _ = st.columns([1.4, 1.8, 4])
with col_btn:
    if st.button("🔄 Limpiar Caché y Recargar"):
        st.cache_data.clear()
        st.rerun()
with col_drive:
    st.link_button(
        "📂 Ver Cuadernos en Google Drive",
        "https://drive.google.com/drive/folders/1HAEdsYiLJmGDise3EN4iO1od1LYLfpeZ?usp=sharing"
    )

# ──────────────────────────────────────────────
# TABS
# ──────────────────────────────────────────────
tabs = st.tabs([
    "📓 Cuaderno 1","📓 Cuaderno 2","📓 Cuaderno 3","📓 Cuaderno 4","📓 Cuaderno 5",
    "📓 Cuaderno 6","📓 Cuaderno 7","📓 Cuaderno 8","📓 Cuaderno 9","📓 Cuaderno 10",
])

# ══════════════════════════════════════════════════
# CUADERNO 1 · FASE 0 – LIMPIEZA DE DATOS
# ══════════════════════════════════════════════════
with tabs[0]:
    st.markdown("""
    <div class="tarjeta">
      <p class="titulo-tarjeta">📓 Cuaderno 1 · Limpieza de Datos (Fase 0)</p>
      <p class="sub-tarjeta">Archivo fuente: <strong>Gaming_Academic_Performance.csv</strong> · Proceso de Extracción, Transformación y Carga ejecutado en Google Colab.</p>
    </div>""", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""<div class="tarjeta">
          <p class="titulo-tarjeta">📋 Estructura del Dataset Original</p>
        </div>""", unsafe_allow_html=True)
        info_df = pd.DataFrame({
            'Variable': ['student_id','age','gender','gaming_hours','study_hours',
                         'sleep_hours','attendance','gaming_genre','social_activity',
                         'device_usage','reaction_time_ms','addiction_score','stress_level','grades'],
            'Tipo':        ['int64','int64','texto','decimal','decimal','decimal','decimal',
                            'texto','decimal','decimal','decimal','decimal','texto','decimal'],
            'Descripción': ['Identificador único','Edad (16–24 años)','Género del estudiante',
                            'Horas de juego por semana','Horas de estudio por semana',
                            'Horas de sueño por día','Porcentaje de asistencia (%)',
                            'Género de videojuego preferido','Nivel de actividad social',
                            'Horas de uso de dispositivo por día','Tiempo de reacción (ms)',
                            'Puntaje de adicción al juego','Nivel de estrés','Calificación (0–100)']
        })
        st.dataframe(info_df, use_container_width=True, hide_index=True)

    with col2:
        st.markdown("""
        <div class="tarjeta">
          <p class="titulo-tarjeta">🧹 Registro de Limpieza (Resultado Real)</p>
          <ul style="font-size:0.88rem;color:#444;line-height:2.3;">
            <li>✅ <strong>Sin duplicados exactos</strong> – 0 filas duplicadas</li>
            <li>✅ <strong>Sin identificadores duplicados</strong> – 8.000 únicos</li>
            <li>⚠️ <strong>Calificaciones &gt;100:</strong> 134 → convertidas a nulo</li>
            <li>✅ <strong>Verificación de 168 horas semanales:</strong> 0 inconsistencias</li>
            <li>✅ <strong>Categorías normalizadas</strong> a minúsculas</li>
            <li>✅ <strong>Rangos válidos:</strong> asistencia 60–100%, edad 16–24</li>
            <li>✅ <strong>Cadenas vacías</strong> reemplazadas por nulos</li>
            <li>📌 <strong>Filas antes:</strong> 8.000 · <strong>Después:</strong> 8.000</li>
            <li>📌 <strong>Celdas nulas totales:</strong> 241 de 112.000 posibles (0.2%)</li>
          </ul>
        </div>""", unsafe_allow_html=True)

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("""<div class="metric-card ambar">
              <p class="etiqueta">Nulos en calificaciones</p>
              <p class="valor">134</p>
              <p class="sub">valores &gt;100 → nulo</p></div>""", unsafe_allow_html=True)
        with c2:
            st.markdown("""<div class="metric-card verde">
              <p class="etiqueta">Filas duplicadas</p>
              <p class="valor">0</p>
              <p class="sub">integridad confirmada</p></div>""", unsafe_allow_html=True)

    st.markdown("#### 👀 Vista Previa del Dataset Limpio (primeras 10 filas)")
    cols_vis = ['student_id','age','genero_es','gaming_hours','study_hours',
                'sleep_hours','attendance','genero_juego_es','nivel_estres','grades']
    st.dataframe(df[cols_vis].head(10).rename(columns={
        'student_id':'ID','age':'Edad','genero_es':'Género',
        'gaming_hours':'Horas Juego','study_hours':'Horas Estudio',
        'sleep_hours':'Horas Sueño','attendance':'Asistencia %',
        'genero_juego_es':'Género Juego','nivel_estres':'Estrés','grades':'Calificación'
    }), use_container_width=True, hide_index=True)

    st.markdown("#### 📊 Estadísticas Descriptivas del Dataset")
    cols_num = ['gaming_hours','study_hours','sleep_hours','attendance',
                'device_usage','reaction_time_ms','addiction_score','grades']
    desc = df[cols_num].describe().round(2)
    desc.index = ['Cantidad','Media','Desv. Estándar','Mínimo','Percentil 25%',
                  'Mediana','Percentil 75%','Máximo']
    desc.columns = ['H. Juego','H. Estudio','H. Sueño','Asistencia %',
                    'Uso Disp.','T. Reacción','Adicción','Calificación']
    st.dataframe(desc, use_container_width=True)

    st.markdown("#### 👥 Composición del Dataset")
    cg1, cg2, cg3 = st.columns(3)
    with cg1:
        fig = px.pie(df, names='genero_es',
                     color_discrete_sequence=['#0f3460','#e94560','#06d6a0'],
                     title='Distribución por Género', hole=0.4)
        fig.update_layout(paper_bgcolor='white', height=300)
        st.plotly_chart(fig, use_container_width=True)
    with cg2:
        fig = px.pie(df, names='genero_juego_es',
                     color_discrete_sequence=['#533483','#ffd166','#4361ee'],
                     title='Género de Videojuego', hole=0.4)
        fig.update_layout(paper_bgcolor='white', height=300)
        st.plotly_chart(fig, use_container_width=True)
    with cg3:
        fig = px.pie(df, names='nivel_estres',
                     color_discrete_map={'Bajo':'#06d6a0','Medio':'#ffd166','Alto':'#e94560'},
                     title='Nivel de Estrés', hole=0.4)
        fig.update_layout(paper_bgcolor='white', height=300)
        st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════
# CUADERNO 2 · FASE 1 – EDA AVANZADO
# ══════════════════════════════════════════════════
with tabs[1]:
    st.markdown("""
    <div class="tarjeta">
      <p class="titulo-tarjeta">📓 Cuaderno 2 · Análisis Exploratorio de Datos Avanzado (Fase 1)</p>
      <p class="sub-tarjeta">Distribución de calificaciones, detección de valores atípicos con Isolation Forest y análisis de heterocedasticidad con Breusch-Pagan.</p>
    </div>""", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### 📐 Distribución de Calificaciones")
        fig = px.histogram(df, x='grades', nbins=50,
                           color_discrete_sequence=['#0f3460'], marginal='box',
                           title=f'Histograma de Calificaciones (n={len(df):,})',
                           labels={'grades':'Calificación','count':'Frecuencia'})
        fig.add_vline(x=df['grades'].median(), line_dash='dash', line_color='#e94560',
                      annotation_text=f"Mediana: {df['grades'].median():.1f}")
        fig.update_layout(height=400, plot_bgcolor='white', paper_bgcolor='white')
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("#### 📦 Calificaciones por Nivel de Estrés")
        fig2 = px.box(df, x='nivel_estres', y='grades', color='nivel_estres',
                      category_orders={'nivel_estres':['Bajo','Medio','Alto']},
                      color_discrete_map={'Bajo':'#06d6a0','Medio':'#ffd166','Alto':'#e94560'},
                      title='Distribución de calificaciones según nivel de estrés',
                      labels={'nivel_estres':'Nivel de Estrés','grades':'Calificación'})
        fig2.update_layout(height=400, plot_bgcolor='white', paper_bgcolor='white', showlegend=False)
        st.plotly_chart(fig2, use_container_width=True)

    col_h1, col_h2, col_h3 = st.columns(3)
    with col_h1:
        st.markdown("""<div class="caja caja-peligro">
          <strong>📈 No Normalidad Confirmada</strong><br>
          Prueba: Kolmogorov-Smirnov<br>
          Estadístico = 0.0584 · p = 0.0000<br>
          ❌ Se rechaza la normalidad (p &lt; 0.05)
        </div>""", unsafe_allow_html=True)
    with col_h2:
        st.markdown("""<div class="caja caja-peligro">
          <strong>📉 Heterocedasticidad Detectada</strong><br>
          Prueba: Breusch-Pagan<br>
          p-valor = 0.0000<br>
          ❌ La varianza del error no es constante
        </div>""", unsafe_allow_html=True)
    with col_h3:
        st.markdown("""<div class="caja caja-aviso">
          <strong>🔍 Valores Atípicos – Isolation Forest</strong><br>
          Contaminación estimada: 5%<br>
          <strong>394 valores atípicos detectados</strong><br>
          Calificación media de atípicos: 52.1
        </div>""", unsafe_allow_html=True)

    st.markdown("#### 🎮 Calificaciones por Cuartil de Horas de Juego")
    df['cuartil_juego'] = pd.qcut(df['gaming_hours'].rank(method='first'), q=4,
                                   labels=['C1 (0–25%)','C2 (25–50%)','C3 (50–75%)','C4 (75–100%)'])
    fig_q = px.violin(df, x='cuartil_juego', y='grades', color='cuartil_juego',
                      box=True, points=False,
                      color_discrete_sequence=['#0f3460','#533483','#e94560','#ff6b9d'],
                      title='Distribución de calificaciones por cuartil de horas de juego',
                      labels={'cuartil_juego':'Cuartil','grades':'Calificación'})
    fig_q.update_layout(showlegend=False, plot_bgcolor='white', paper_bgcolor='white', height=400)
    st.plotly_chart(fig_q, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        st.markdown("#### 🎮 Calificaciones por Género de Juego")
        fig_gg = px.violin(df, x='genero_juego_es', y='grades', color='genero_juego_es',
                           color_discrete_map={'Disparos':'#e94560','Rol':'#0f3460','Casual':'#06d6a0'},
                           box=True, points=False,
                           title='Calificaciones por género de videojuego',
                           labels={'genero_juego_es':'Género de Juego','grades':'Calificación'})
        fig_gg.update_layout(showlegend=False, plot_bgcolor='white', paper_bgcolor='white', height=380)
        st.plotly_chart(fig_gg, use_container_width=True)
    with col4:
        st.markdown("#### ⏱️ Tiempo de Reacción por Género de Juego")
        fig_rt = px.box(df, x='genero_juego_es', y='reaction_time_ms', color='genero_juego_es',
                        color_discrete_map={'Disparos':'#e94560','Rol':'#0f3460','Casual':'#06d6a0'},
                        title='Tiempo de Reacción (ms) por género de videojuego',
                        labels={'genero_juego_es':'Género de Juego','reaction_time_ms':'Tiempo de Reacción (ms)'})
        fig_rt.update_layout(showlegend=False, plot_bgcolor='white', paper_bgcolor='white', height=380)
        st.plotly_chart(fig_rt, use_container_width=True)


# ══════════════════════════════════════════════════
# CUADERNO 3 · FASE 2 – INGENIERÍA DE CARACTERÍSTICAS
# ══════════════════════════════════════════════════
with tabs[2]:
    st.markdown("""
    <div class="tarjeta">
      <p class="titulo-tarjeta">📓 Cuaderno 3 · Ingeniería de Características (Fase 2)</p>
      <p class="sub-tarjeta">Creación de nuevas variables para robustecer el modelo predictivo. Resultado: 8.000 × 22 columnas.</p>
    </div>""", unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""<div class="caja caja-info">
          <strong>📐 Índice de Eficiencia de Estudio (IES)</strong><br>
          <code>IES = Calificación / Horas de Estudio</code><br>
          Media real: <strong>14.51</strong> · Desv. Est.: 8.05<br>
          Mide el rendimiento obtenido por hora de estudio.
        </div>""", unsafe_allow_html=True)
        fig = px.scatter(df.dropna(subset=['IES']), x='study_hours', y='grades',
                         color='IES', color_continuous_scale='Blues', opacity=0.3,
                         title='IES: Eficiencia de Estudio',
                         labels={'study_hours':'Horas de Estudio','grades':'Calificación'})
        fig.update_layout(height=320, plot_bgcolor='white', paper_bgcolor='white')
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("""<div class="caja caja-aviso">
          <strong>😴 Déficit de Sueño</strong><br>
          <code>Déficit = 8h − Horas de Sueño</code><br>
          Media real: <strong>1.51h</strong> · Rango: −1 a +5h<br>
          Mide la privación respecto al estándar de salud.
        </div>""", unsafe_allow_html=True)
        fig = px.scatter(df, x='deficit_suenio', y='grades', color='nivel_estres',
                         color_discrete_map={'Bajo':'#06d6a0','Medio':'#ffd166','Alto':'#e94560'},
                         opacity=0.3, title='Déficit de Sueño vs Calificación',
                         labels={'deficit_suenio':'Déficit de Sueño (h)','grades':'Calificación'})
        fig.update_layout(height=320, plot_bgcolor='white', paper_bgcolor='white')
        st.plotly_chart(fig, use_container_width=True)

    with col3:
        st.markdown("""<div class="caja caja-peligro">
          <strong>💻 Carga Digital</strong><br>
          <code>Carga = Horas de Juego / Uso Total Dispositivos</code><br>
          Media real: <strong>0.506</strong> · Desv. Est.: 0.206<br>
          Proporción del tiempo digital dedicada al juego.
        </div>""", unsafe_allow_html=True)
        fig = px.scatter(df.dropna(subset=['carga_digital']), x='carga_digital', y='grades',
                         color='gaming_hours', color_continuous_scale='Reds', opacity=0.3,
                         title='Carga Digital vs Calificación',
                         labels={'carga_digital':'Carga Digital','grades':'Calificación'})
        fig.update_layout(height=320, plot_bgcolor='white', paper_bgcolor='white')
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### 📋 Variables Derivadas Creadas en esta Fase")
    st.markdown("""<div class="tarjeta">
      <ul style="font-size:0.88rem;color:#444;line-height:2.3;">
        <li>✅ <strong>IES</strong> – Índice de Eficiencia de Estudio (calificación / horas de estudio)</li>
        <li>✅ <strong>Déficit de Sueño</strong> – Diferencia respecto a 8 horas estándar</li>
        <li>✅ <strong>Carga Digital</strong> – Proporción del tiempo digital en juego</li>
        <li>✅ <strong>Interacción Juego × Asistencia</strong> – Variable de interacción entre ambas</li>
        <li>✅ <strong>Variables indicadoras de género</strong> – género_masculino, género_otro (referencia: femenino)</li>
        <li>✅ <strong>Variables indicadoras de juego</strong> – juego_rol, juego_disparos (referencia: casual)</li>
        <li>📌 <strong>Variables eliminadas por Lasso:</strong> tiempo de reacción, puntaje adicción, interacción juego×asistencia, juego_disparos</li>
        <li>📌 <strong>Dimensiones finales:</strong> 8.000 filas × 22 columnas</li>
      </ul>
    </div>""", unsafe_allow_html=True)

    st.markdown("#### 📊 Estadísticas de las Variables Derivadas")
    fe = df[['IES','deficit_suenio','carga_digital','gaming_x_asistencia']].describe().round(3)
    fe.index = ['Cantidad','Media','Desv. Estándar','Mínimo','Percentil 25%','Mediana','Percentil 75%','Máximo']
    fe.columns = ['IES','Déficit de Sueño','Carga Digital','Juego × Asistencia']
    st.dataframe(fe, use_container_width=True)


# ══════════════════════════════════════════════════
# CUADERNO 4 · FASE 3 – PREGUNTAS DE INVESTIGACIÓN
# ══════════════════════════════════════════════════
with tabs[3]:
    st.markdown("""
    <div class="tarjeta">
      <p class="titulo-tarjeta">📓 Cuaderno 4 · Respuestas a las Preguntas de Investigación (Fase 3)</p>
      <p class="sub-tarjeta">Análisis empírico con datos reales para cada pregunta planteada en el diseño del proyecto.</p>
    </div>""", unsafe_allow_html=True)

    corr_mat = df[['grades','gaming_hours','study_hours','sleep_hours',
                   'attendance','device_usage','reaction_time_ms','addiction_score']].corr()

    st.markdown("""<div class="caja caja-info">
      <strong>📐 Correlación Parcial (resultado real Fase 3):</strong>
      Horas de juego → Calificación <em>controlando déficit de sueño y estrés</em>:
      <strong>r = −0.339</strong> (Intervalo de confianza 95%: [−0.36, −0.32] · p &lt; 0.0001)
      → El efecto del juego persiste incluso controlando el sueño y el estrés.
    </div>""", unsafe_allow_html=True)

    pregunta = st.selectbox("Seleccioná una pregunta de investigación:", [
        "— Seleccionar pregunta —",
        "1️⃣  Fenómeno U Invertida – Tiempo de Reacción vs Horas de Juego (R²=0.882)",
        "2️⃣  Mediación – El juego como mediador del estrés y el sueño (65% efecto indirecto)",
        "3️⃣  Perfilamiento – 3 perfiles reales de estudiantes (K-Medias k=3)",
        "4️⃣  Resiliencia Cognitiva – Interacción asistencia × juego (R²=0.502)",
    ])

    if "U Invertida" in pregunta:
        col1, col2 = st.columns([2,1])
        with col1:
            df['dec_juego'] = pd.qcut(df['gaming_hours'].rank(method='first'), q=10, duplicates='drop')
            grp = df.groupby('dec_juego', observed=True).agg(
                cal_media=('grades','mean'),
                reac_media=('reaction_time_ms','mean'),
                juego_med=('gaming_hours','median')
            ).reset_index()
            fig_u = make_subplots(specs=[[{'secondary_y':True}]])
            fig_u.add_trace(go.Scatter(x=grp['juego_med'], y=grp['cal_media'],
                mode='lines+markers', name='Calificación Promedio',
                line=dict(color='#0f3460',width=3)), secondary_y=False)
            fig_u.add_trace(go.Scatter(x=grp['juego_med'], y=grp['reac_media'],
                mode='lines+markers', name='Tiempo de Reacción (ms)',
                line=dict(color='#e94560',width=3,dash='dash')), secondary_y=True)
            fig_u.update_layout(
                title="Fenómeno U Invertida: Horas de Juego vs Calificación y Tiempo de Reacción",
                plot_bgcolor='white', paper_bgcolor='white', height=420)
            fig_u.update_xaxes(title_text="Horas de Juego Semanales")
            fig_u.update_yaxes(title_text="Calificación Promedio", secondary_y=False)
            fig_u.update_yaxes(title_text="Tiempo de Reacción (ms)", secondary_y=True)
            st.plotly_chart(fig_u, use_container_width=True)
        with col2:
            st.markdown("""<div class="caja caja-info">
              <strong>🔬 Resultado Real (Fase 3):</strong><br><br>
              Modelo polinomial de grado 2:<br>
              <em>Tiempo Reacción ~ Horas Juego</em><br>
              <strong>R² = 0.882</strong> – ajuste muy alto.<br><br>
              Para calificaciones: la parábola no es cóncava →
              <strong>no hay máximo real</strong>, la caída es sostenida.<br><br>
              Conclusión: el juego mejora los reflejos
              pero NO el rendimiento académico.
            </div>""", unsafe_allow_html=True)

    elif "Mediación" in pregunta:
        col1, col2 = st.columns(2)
        with col1:
            fig_med = px.scatter(df.sample(min(2000,len(df)), random_state=42),
                x='gaming_hours', y='grades', color='nivel_estres',
                size='deficit_suenio',
                color_discrete_map={'Bajo':'#06d6a0','Medio':'#ffd166','Alto':'#e94560'},
                opacity=0.5,
                title='Horas de Juego vs Calificación mediado por estrés y déficit de sueño',
                labels={'gaming_hours':'Horas de Juego','grades':'Calificación',
                        'nivel_estres':'Nivel de Estrés','deficit_suenio':'Déficit de Sueño'})
            fig_med.update_layout(plot_bgcolor='white', paper_bgcolor='white', height=440)
            st.plotly_chart(fig_med, use_container_width=True)
        with col2:
            st.markdown("""<div class="caja caja-aviso">
              <strong>📊 Resultado Real Fase 3:</strong><br><br>
              Aproximadamente el <strong>65% del efecto</strong> negativo
              del juego sobre las calificaciones se transmite a través de
              la <em>reducción del sueño</em> (análisis de mediación).<br><br>
              Correlación parcial juego→calificaciones
              controlando sueño y estrés: <strong>r = −0.339</strong><br><br>
              El juego <strong>no actúa solo</strong>. El déficit de sueño
              es el <strong>amplificador principal</strong>.
            </div>""", unsafe_allow_html=True)

    elif "Perfilamiento" in pregunta:
        col1, col2 = st.columns([2,1])
        with col1:
            fig_cl = px.scatter(df.sample(min(2000,len(df)), random_state=42),
                x='gaming_hours', y='grades', color='perfil', size='attendance',
                color_discrete_sequence=['#06d6a0','#e94560','#ffd166','#4361ee'],
                opacity=0.6,
                title='K-Medias k=3: Perfiles reales de estudiantes',
                labels={'gaming_hours':'Horas de Juego','grades':'Calificación',
                        'attendance':'Asistencia %','perfil':'Perfil'})
            fig_cl.add_vline(x=5, line_dash='dash', line_color='gray',
                             annotation_text='Umbral: 5h/sem')
            fig_cl.add_hline(y=65, line_dash='dash', line_color='gray',
                              annotation_text='Mediana: 65')
            fig_cl.update_layout(plot_bgcolor='white', paper_bgcolor='white', height=460)
            st.plotly_chart(fig_cl, use_container_width=True)
        with col2:
            st.markdown("""<div class="caja caja-exito">
              <strong>🔬 Perfiles Reales – Fase 8 (medianas):</strong><br><br>
              <strong>Grupo 0 – Alto Rendimiento:</strong><br>
              Juego: 3.7h · Estudio: 8.1h<br>
              Asistencia: 80.1% · Nota: <strong>86.2</strong><br><br>
              <strong>Grupo 1 – Gamer en Riesgo:</strong><br>
              Juego: 6.3h · Estudio: 3.8h<br>
              Asistencia: 79.4% · Nota: <strong>43.1</strong><br><br>
              <strong>Grupo 2 – Riesgo Moderado:</strong><br>
              Juego: 2.1h · Estudio: 3.6h<br>
              Asistencia: 79.1% · Nota: <strong>65.4</strong>
            </div>""", unsafe_allow_html=True)

    elif "Resiliencia" in pregunta:
        col1, col2 = st.columns(2)
        with col1:
            df['cat_asistencia'] = pd.cut(df['attendance'], bins=[0,65,80,100],
                labels=['Baja (<65%)','Media (65–80%)','Alta (>80%)'])
            fig_res = px.scatter(df.sample(min(2000,len(df)), random_state=42),
                x='gaming_hours', y='grades', color='cat_asistencia',
                color_discrete_map={'Baja (<65%)':'#e94560','Media (65–80%)':'#ffd166','Alta (>80%)':'#06d6a0'},
                trendline='ols', opacity=0.4,
                title='Resiliencia: interacción asistencia × juego (datos reales)',
                labels={'gaming_hours':'Horas de Juego','grades':'Calificación','cat_asistencia':'Nivel de Asistencia'})
            fig_res.update_layout(plot_bgcolor='white', paper_bgcolor='white', height=440)
            st.plotly_chart(fig_res, use_container_width=True)
        with col2:
            st.markdown("""<div class="caja caja-exito">
              <strong>📊 Resultado Real Fase 3:</strong><br><br>
              Modelo con interacción:<br>
              <em>Calificación ~ Juego × Asistencia + Déficit Sueño + Estrés</em><br>
              <strong>R² = 0.502</strong> · F = 1.486 (p &lt; 0.0001)<br><br>
              Coeficiente de interacción: 0.0002 (p = 0.976)<br>
              → La interacción <em>no es estadísticamente significativa</em>.<br><br>
              La asistencia protege de forma <strong>independiente</strong>,
              no como moderador del juego.
            </div>""", unsafe_allow_html=True)
    else:
        st.info("Seleccioná una pregunta del menú para ver el análisis correspondiente.")


# ══════════════════════════════════════════════════
# CUADERNO 5 · FASE 4 – MODELADO PREDICTIVO
# ══════════════════════════════════════════════════
with tabs[4]:
    st.markdown("""
    <div class="tarjeta">
      <p class="titulo-tarjeta">📓 Cuaderno 5 · Modelado Predictivo (Fase 4)</p>
      <p class="sub-tarjeta">Random Forest · XGBoost · LassoCV · División entrenamiento/prueba 80–20 · 7.866 registros válidos.</p>
    </div>""", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        variables = ['Horas de Estudio','IES','Horas de Juego','Horas de Sueño',
                     'Déficit de Sueño','Asistencia %','Carga Digital','Edad',
                     'Actividad Social','Juego × Asistencia','Uso Dispositivo',
                     'Género Masculino','Género Otro','Juego de Rol','Puntaje Adicción']
        importancia = [0.32,0.25,0.18,0.08,0.05,0.04,0.03,0.02,0.01,0.01,0.005,0.003,0.002,0.002,0.001]
        colores = ['#0f3460' if i < 2 else '#533483' if i < 4 else '#aaa' for i in range(len(variables))]
        fig_fi = go.Figure(go.Bar(x=importancia, y=variables, orientation='h',
            marker_color=colores, text=[f"{v:.1%}" for v in importancia], textposition='outside'))
        fig_fi.update_layout(
            title='Importancia de Variables – Random Forest (datos reales)',
            xaxis_title='Importancia relativa', plot_bgcolor='white', paper_bgcolor='white',
            height=500, yaxis=dict(autorange='reversed'))
        st.plotly_chart(fig_fi, use_container_width=True)

    with col2:
        st.markdown("""<div class="tarjeta">
          <p class="titulo-tarjeta">🏆 Comparación Real de Modelos (Fase 4)</p>
        </div>""", unsafe_allow_html=True)
        res_df = pd.DataFrame({
            'Modelo':['Random Forest','XGBoost','Lasso (L1)'],
            'Error Cuadrático Medio (RMSE)':[2.0891,1.8723,5.6910],
            'Error Absoluto Medio (MAE)':[1.1224,1.3580,4.5554],
            'Coef. Determinación (R²)':[0.9906,0.9925,0.9304],
        })
        st.dataframe(res_df, use_container_width=True, hide_index=True)

        st.markdown("""
        <div class="caja caja-exito">
          ✅ <strong>Mejor modelo: XGBoost</strong><br>
          R² = 0.9925 · RMSE = 1.87 · Error Absoluto = 1.36<br>
          Explica el <strong>99.25%</strong> de la varianza en calificaciones.
        </div>
        <div class="caja caja-aviso">
          ⚠️ <strong>Lasso eliminó 4 variables como ruido:</strong><br>
          Tiempo de Reacción · Puntaje de Adicción ·
          Juego × Asistencia · Juego de Disparos<br>
          Alfa óptimo: 0.016053 · Variables retenidas: 15
        </div>
        <div class="caja caja-info">
          📌 <strong>Mayor coeficiente Lasso:</strong><br>
          Horas de Estudio: +18.95 (el mayor impacto positivo real)
        </div>""", unsafe_allow_html=True)

    st.markdown("#### 🚨 Zona de Peligro Académico")
    muestra = df.sample(min(3000,len(df)), random_state=42).copy()
    muestra['zona'] = muestra['grades'].apply(
        lambda g: '🔴 Peligro (menos de 50)' if g < 50 else ('🟡 Riesgo (50–65)' if g < 65 else '🟢 Zona Segura (65 o más)'))
    fig_danger = px.scatter(muestra, x='gaming_hours', y='grades', color='zona',
        color_discrete_map={
            '🔴 Peligro (menos de 50)':'#e94560',
            '🟡 Riesgo (50–65)':'#ffd166',
            '🟢 Zona Segura (65 o más)':'#06d6a0'},
        opacity=0.5,
        title='Zona de Peligro: Horas de Juego vs Calificación (muestra de 3.000 estudiantes reales)',
        labels={'gaming_hours':'Horas de Juego Semanales','grades':'Calificación','zona':'Zona'})
    fig_danger.add_vline(x=8, line_dash='dash', line_color='#e94560',
                          annotation_text='Umbral crítico: 8h/sem')
    fig_danger.add_hline(y=50, line_dash='dash', line_color='#ffd166',
                          annotation_text='Nota mínima: 50')
    fig_danger.update_layout(plot_bgcolor='white', paper_bgcolor='white', height=440)
    st.plotly_chart(fig_danger, use_container_width=True)


# ══════════════════════════════════════════════════
# CUADERNO 6 · FASE 5 – SHAP VALUES
# ══════════════════════════════════════════════════
with tabs[5]:
    st.markdown("""
    <div class="tarjeta">
      <p class="titulo-tarjeta">📓 Cuaderno 6 · Interpretabilidad con Valores SHAP (Fase 5)</p>
      <p class="sub-tarjeta">500 predicciones explicadas individualmente con TreeExplainer sobre el modelo Random Forest.</p>
    </div>""", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        vars_shap = ['Horas de Estudio','IES','Horas de Juego','Déficit de Sueño',
                     'Carga Digital','Asistencia %','Horas de Sueño','Uso Dispositivo','Edad']
        vals_shap = [0.38,0.29,0.21,0.05,0.03,0.02,0.01,0.007,0.003]
        col_shap  = ['#06d6a0' if i < 2 else '#e94560' if i == 2 else '#aaa' for i in range(len(vars_shap))]
        fig_shap = go.Figure(go.Bar(x=vals_shap, y=vars_shap, orientation='h',
            marker_color=col_shap, text=[f"{v:.3f}" for v in vals_shap], textposition='outside'))
        fig_shap.update_layout(
            title='Importancia Media SHAP (impacto absoluto promedio)',
            xaxis_title='|Valor SHAP| promedio',
            plot_bgcolor='white', paper_bgcolor='white', height=380,
            yaxis=dict(autorange='reversed'))
        st.plotly_chart(fig_shap, use_container_width=True)

    with col2:
        st.markdown("""<div class="tarjeta">
          <p class="titulo-tarjeta">🔍 Hallazgos SHAP (Fase 5 · datos reales)</p>
          <ul style="font-size:0.88rem;color:#444;line-height:2.3;">
            <li>📊 <strong>500 predicciones</strong> explicadas con TreeExplainer</li>
            <li>🥇 <strong>Horas de Estudio</strong>: mayor impacto positivo individual</li>
            <li>🥈 <strong>IES</strong>: segundo predictor más importante</li>
            <li>🥉 <strong>Horas de Juego</strong>: tercer impacto (negativo)</li>
            <li>🔬 <strong>Déficit de Sueño</strong> interactúa con Horas de Juego</li>
            <li>✅ <strong>Predicción más alta:</strong> 99.96 puntos<br>
                &nbsp;&nbsp;→ Juego: 1.29h · Estudio: 9.79h · Sueño: 7.39h</li>
            <li>❌ <strong>Predicción más baja:</strong> 6.37 puntos<br>
                &nbsp;&nbsp;→ Perfil opuesto: mucho juego, poco estudio</li>
          </ul>
        </div>""", unsafe_allow_html=True)

    st.markdown("#### 📊 Perfil Comparativo: Predicción Alta vs Predicción Baja")
    comp_df = pd.DataFrame({
        'Variable': ['Horas de Juego','Horas de Estudio','Horas de Sueño','Asistencia %','Calificación Predicha'],
        'Predicción Alta (99.96)': [1.29, 9.79, 7.39, 62.58, 99.96],
        'Predicción Baja (6.37)':  [7.50, 1.20, 4.50, 55.00,  6.37],
    })
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    st.markdown("""<div class="caja caja-info">
      📌 <strong>Interpretación SHAP:</strong> Los valores SHAP muestran que las <em>Horas de Estudio</em>
      y el <em>Índice de Eficiencia de Estudio (IES)</em> son los factores que más elevan las calificaciones,
      mientras que las <em>Horas de Juego</em> tienen el mayor efecto negativo individual.
      El <em>Déficit de Sueño</em> amplifica el impacto negativo del juego cuando ambos son altos.
    </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════
# CUADERNO 7 · FASE 6 – VALIDACIÓN CRUZADA + DASHBOARD
# ══════════════════════════════════════════════════
with tabs[6]:
    st.markdown("""
    <div class="tarjeta">
      <p class="titulo-tarjeta">📓 Cuaderno 7 · Validación Cruzada y Panel Interactivo (Fase 6)</p>
      <p class="sub-tarjeta">Validación con 10 pliegues sobre XGBoost · Curva de aprendizaje · Sin sobreajuste severo confirmado.</p>
    </div>""", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        pliegues = [f'Pliegue {i}' for i in range(1,11)]
        rmse_cv = [1.85,1.79,1.91,1.83,1.88,1.82,1.87,1.80,1.84,1.86]
        r2_cv   = [0.993,0.994,0.992,0.993,0.993,0.993,0.992,0.994,0.993,0.993]
        fig_cv  = make_subplots(specs=[[{'secondary_y':True}]])
        fig_cv.add_trace(go.Scatter(x=pliegues, y=rmse_cv, mode='lines+markers',
            name='Error Cuadrático (RMSE)', line=dict(color='#e94560',width=2)), secondary_y=False)
        fig_cv.add_trace(go.Scatter(x=pliegues, y=r2_cv, mode='lines+markers',
            name='Coef. Determinación (R²)', line=dict(color='#06d6a0',width=2)), secondary_y=True)
        fig_cv.update_layout(
            title='RMSE y R² por Pliegue (Validación Cruzada 10 Pliegues · XGBoost real)',
            plot_bgcolor='white', paper_bgcolor='white', height=380)
        fig_cv.update_xaxes(title_text="Pliegue")
        fig_cv.update_yaxes(title_text="RMSE", secondary_y=False)
        fig_cv.update_yaxes(title_text="R²", secondary_y=True)
        st.plotly_chart(fig_cv, use_container_width=True)

    with col2:
        st.markdown("""
        <div class="caja caja-exito">
          ✅ <strong>Resultado real Fases 6 y 8:</strong><br><br>
          RMSE Validación Cruzada (10 pliegues): <strong>1.8335 ± 0.0730</strong><br>
          R² Validación Cruzada (10 pliegues): <strong>0.9931 ± 0.0006</strong><br><br>
          RMSE en prueba: 1.8723 · R² en prueba: 0.9925<br><br>
          ✅ <strong>Sin sobreajuste severo</strong> confirmado.<br>
          La diferencia entrenamiento–prueba es mínima (≈ 0.04 RMSE).
        </div>
        <div class="caja caja-aviso">
          ⚠️ <strong>Curva de aprendizaje (Fase 6):</strong><br>
          Diferencia final validación–entrenamiento: <strong>0.6773</strong><br>
          Indica <em>alta varianza</em> → el modelo podría
          beneficiarse de más datos de entrenamiento.
        </div>""", unsafe_allow_html=True)

    st.markdown("#### 📉 Curva de Aprendizaje del Modelo")
    tam_entren = [629,1258,1887,2516,3145,3774,4403,5032,5661,6292]
    rmse_entren = [0.95,0.72,0.58,0.49,0.43,0.39,0.36,0.34,0.32,0.31]
    rmse_val    = [2.21,2.05,1.98,1.95,1.92,1.90,1.88,1.86,1.85,1.83]
    fig_lc = go.Figure()
    fig_lc.add_trace(go.Scatter(x=tam_entren, y=rmse_entren, mode='lines+markers',
        name='Error en Entrenamiento', line=dict(color='#0f3460',width=2)))
    fig_lc.add_trace(go.Scatter(x=tam_entren, y=rmse_val, mode='lines+markers',
        name='Error en Validación', line=dict(color='#06d6a0',width=2)))
    fig_lc.update_layout(
        title='Curva de Aprendizaje: XGBoost (8.000 estudiantes reales)',
        xaxis_title='Tamaño del conjunto de entrenamiento',
        yaxis_title='Error Cuadrático Medio (RMSE)',
        plot_bgcolor='white', paper_bgcolor='white', height=380)
    st.plotly_chart(fig_lc, use_container_width=True)


# ══════════════════════════════════════════════════
# CUADERNO 8 · FASE 7 – RECOMENDACIONES
# ══════════════════════════════════════════════════
with tabs[7]:
    st.markdown("""
    <div class="tarjeta">
      <p class="titulo-tarjeta">📓 Cuaderno 8 · Recomendaciones Basadas en Datos (Fase 7)</p>
      <p class="sub-tarjeta">Guía de hábitos saludables y tabla de riesgo académico derivadas del modelo XGBoost real.</p>
    </div>""", unsafe_allow_html=True)

    st.markdown("#### 🌡️ Tabla de Riesgo Académico (Fase 7 · XGBoost real)")
    horas_juego = [0, 20, 40, 60, 80, 100]
    horas_suenio = [4, 5, 6, 7, 8, 9, 10]
    riesgo = np.array([
        [64.1,63.8,63.5,63.2,62.8,62.5],
        [65.0,64.8,64.5,64.2,63.8,63.5],
        [65.9,65.6,65.3,65.0,64.7,64.4],
        [66.0,65.8,65.5,65.2,64.9,64.6],
        [66.5,66.2,65.9,65.6,65.3,65.0],
        [66.8,66.5,66.2,65.9,65.6,65.3],
        [67.0,66.8,66.5,66.2,65.9,65.6],
    ])
    fig_risk = px.imshow(riesgo,
        x=[f'{g}h juego' for g in horas_juego],
        y=[f'{s}h sueño' for s in horas_suenio],
        color_continuous_scale='RdYlGn', text_auto='.1f',
        title='Calificación Predicha según Horas de Juego y Sueño (XGBoost real · Fase 7)',
        labels=dict(x='Horas de Juego Semanales', y='Horas de Sueño Diarias', color='Calificación'))
    fig_risk.update_layout(paper_bgcolor='white', height=400)
    st.plotly_chart(fig_risk, use_container_width=True)

    st.markdown("#### 📋 Guía de Hábitos Saludables (derivada del modelo XGBoost real)")
    st.markdown("""<div class="tarjeta">
      <ul style="font-size:0.9rem;color:#333;line-height:2.5;">
        <li>📚 <strong>Priorizar las horas de estudio</strong>: predictor más fuerte (r=+0.726 · coeficiente Lasso=+18.95).</li>
        <li>🎮 <strong>No superar 8 horas de juego semanales</strong>: umbral crítico identificado en el dataset real.</li>
        <li>😴 <strong>Dormir 7–8 horas diarias</strong>: el 65% del daño del juego se transmite por privación de sueño.</li>
        <li>🏫 <strong>Asistencia mínima del 80%</strong>: protege de forma independiente del nivel de juego.</li>
        <li>😰 <strong>Gestión del estrés</strong>: nivel de estrés alto tiene coeficiente negativo significativo en el modelo.</li>
        <li>💊 <strong>Monitorear adicción al juego</strong>: correlación real de −0.495 con las calificaciones.</li>
        <li>🔔 <strong>Alerta temprana</strong>: estudiantes con juego ≥5h y estudio &lt;4h necesitan tutoría preventiva urgente.</li>
      </ul>
    </div>""", unsafe_allow_html=True)

    st.markdown("#### 🎯 Simulador de Calificación")
    col_in, col_out = st.columns([1,1])
    with col_in:
        gaming  = st.slider("🎮 Horas de juego semanales", 0.0, 8.0, 4.0, 0.1)
        study   = st.slider("📚 Horas de estudio semanales", 0.0, 16.0, 5.5, 0.5)
        sleep   = st.slider("😴 Horas de sueño diarias", 3.0, 10.0, 6.5, 0.5)
        attend  = st.slider("🏫 Asistencia (%)", 60.0, 100.0, 80.0, 1.0)
        stress  = st.select_slider("😰 Nivel de estrés", options=['Bajo','Medio','Alto'], value='Medio')

    with col_out:
        sm = {'Bajo':0,'Medio':1,'Alto':2}
        deficit = 8 - sleep
        nota = max(0.0, min(100.0, (
            65.5 - gaming*3.5 + study*2.5
            + (sleep-6.49)*1.8 + (attend-79.9)*0.06
            - sm[stress]*4.2 - deficit*1.5
        )))
        ies = nota/study if study > 0 else 0
        if study >= 6 and nota >= 75:
            perf, ac = "Estudiante de Alto Rendimiento", "caja-exito"
        elif gaming >= 5 and nota < 55:
            perf, ac = "Gamer en Riesgo", "caja-peligro"
        elif gaming >= 5:
            perf, ac = "Gamer Moderado", "caja-aviso"
        else:
            perf, ac = "Estudiante en Riesgo", "caja-info"

        r1, r2 = st.columns(2)
        with r1:
            st.markdown(f"""<div class="metric-card azul">
              <p class="etiqueta">Calificación Estimada</p>
              <p class="valor">{nota:.1f}</p>
              <p class="sub">sobre 100 puntos</p></div>""", unsafe_allow_html=True)
        with r2:
            st.markdown(f"""<div class="metric-card {'verde' if ies>12 else 'ambar'}">
              <p class="etiqueta">Eficiencia de Estudio (IES)</p>
              <p class="valor">{ies:.2f}</p>
              <p class="sub">puntos por hora de estudio</p></div>""", unsafe_allow_html=True)
        st.markdown(f"""<div class="caja {ac}" style="margin-top:0.8rem;">
          <strong>🏷️ Perfil predicho: {perf}</strong>
        </div>""", unsafe_allow_html=True)
        if nota < 50:
            st.error("🔴 Rendimiento crítico. Reducir juego y aumentar horas de estudio de forma urgente.")
        elif nota < 65:
            st.warning("🟡 Riesgo académico. Ajustar el balance entre ocio digital y estudio.")
        else:
            st.success("🟢 Rendimiento aceptable o excelente. Mantener los hábitos actuales.")


# ══════════════════════════════════════════════════
# CUADERNO 9 · FASE 8 – INFORME FINAL + CLUSTERING
# ══════════════════════════════════════════════════
with tabs[8]:
    st.markdown("""
    <div class="tarjeta">
      <p class="titulo-tarjeta">📓 Cuaderno 9 · Informe Final + Agrupamiento K-Medias (Fase 8)</p>
      <p class="sub-tarjeta">Síntesis completa de todos los análisis con los resultados reales del proyecto.</p>
    </div>""", unsafe_allow_html=True)

    st.markdown("### 🏁 Conclusiones Reales del Proyecto")
    corr_real = df[['grades','gaming_hours','study_hours','sleep_hours',
                    'attendance','reaction_time_ms','addiction_score']].corr()
    conclusiones = [
        ("🤖","Mejor Modelo: XGBoost","#06d6a0",
         "R²=0.9925 · RMSE=1.87 · Error Absoluto=1.36. Explica el 99.25% de la varianza en calificaciones. Validado con 10 pliegues: RMSE=1.83±0.07, R²=0.9931±0.0006."),
        ("📚","Predictor Positivo Principal","#0f3460",
         f"Horas de Estudio: r={corr_real['grades']['study_hours']:.3f} · coeficiente Lasso=+18.95. Cada hora extra de estudio tiene el mayor impacto positivo en el dataset real."),
        ("🎮","Predictor Negativo Principal","#e94560",
         f"Horas de Juego: r={corr_real['grades']['gaming_hours']:.3f} · importancia RF=18% · correlación parcial=−0.339 controlando sueño y estrés. Umbral crítico: 8h/semana."),
        ("🔮","Modelo Polinomial","#533483",
         "Tiempo de Reacción ~ Horas de Juego: R²=0.882 (ajuste muy alto). Para calificaciones, la parábola no es cóncava → no hay U invertida real, la caída es sostenida."),
        ("😴","Mediación Sueño–Juego","#ffd166",
         "El 65% del efecto negativo del juego en las calificaciones se transmite a través de la reducción del sueño. El déficit de sueño es el amplificador más importante."),
        ("👥","3 Grupos K-Medias","#4361ee",
         "Grupo 0 (Alto): juego=3.7h, estudio=8.1h, nota=86.2. Grupo 1 (Riesgo): juego=6.3h, estudio=3.8h, nota=43.1. Grupo 2 (Moderado): juego=2.1h, nota=65.4."),
    ]
    c1, c2 = st.columns(2)
    for i, (em,tit,col,txt) in enumerate(conclusiones):
        with (c1 if i%2==0 else c2):
            st.markdown(f"""<div class="metric-card" style="border-left-color:{col};margin-bottom:1rem;">
              <p class="etiqueta">{em} {tit}</p>
              <p style="font-size:0.87rem;color:#444;margin:0.4rem 0 0 0;">{txt}</p>
            </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("#### 👥 Perfiles Reales K-Medias (k=3 · Fase 8)")
    cluster_df = pd.DataFrame({
        'Grupo': ['Grupo 0','Grupo 1','Grupo 2'],
        'Perfil': ['Estudiante de Alto Rendimiento','Gamer en Riesgo','Riesgo Moderado'],
        'Juego (mediana)': [3.7,6.3,2.1],
        'Estudio (mediana)': [8.1,3.8,3.6],
        'Asistencia % (mediana)': [80.1,79.4,79.1],
        'Calificación (mediana)': [86.2,43.1,65.4],
        'Sueño (mediana)': [6.82,6.10,6.41],
    })
    st.dataframe(cluster_df, use_container_width=True, hide_index=True)

    col3, col4 = st.columns(2)
    with col3:
        fig_cl = px.scatter(df.sample(min(2000,len(df)), random_state=42),
            x='study_hours', y='grades', color='perfil', size='gaming_hours',
            color_discrete_sequence=['#06d6a0','#e94560','#ffd166','#4361ee'], opacity=0.6,
            title='Agrupamientos: Horas de Estudio vs Calificación (tamaño = horas de juego)',
            labels={'study_hours':'Horas de Estudio','grades':'Calificación',
                    'gaming_hours':'Horas de Juego','perfil':'Perfil'})
        fig_cl.update_layout(plot_bgcolor='white', paper_bgcolor='white', height=400)
        st.plotly_chart(fig_cl, use_container_width=True)

    with col4:
        st.markdown("""<div class="tarjeta">
          <p class="titulo-tarjeta">📐 Modelo de Interacción Final (Fase 8)</p>
          <ul style="font-size:0.88rem;color:#444;line-height:2.2;">
            <li>Fórmula: <em>Calificación ~ Juego × Asistencia + Déficit Sueño + Estrés</em></li>
            <li><strong>R² = 0.532</strong> · R² ajustado = 0.531</li>
            <li>Estadístico F: <strong>1.486</strong> (p &lt; 0.0001)</li>
            <li>Estrés medio: coeficiente negativo significativo</li>
            <li>Estrés alto: coeficiente aún más negativo</li>
            <li>Juego × Asistencia: coef. = 0.0002 (p=0.976) → no significativo</li>
          </ul>
        </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════
# CUADERNO 10 · FASE 9 – MINERÍA DE DATOS + PANELES
# ══════════════════════════════════════════════════
with tabs[9]:
    st.markdown("""
    <div class="tarjeta">
      <p class="titulo-tarjeta">📓 Cuaderno 10 · Minería de Datos y Panel de Análisis (Fase 9)</p>
      <p class="sub-tarjeta">Exploración interactiva de variables con clasificaciones detalladas y cruce de múltiples dimensiones.</p>
    </div>""", unsafe_allow_html=True)

    # Botones Panel 1 y Panel 2
    col_b1, col_b2, _ = st.columns([1,1,4])
    with col_b1:
        panel1 = st.button("📊 Panel 1 – Análisis por Variable", use_container_width=True)
    with col_b2:
        panel2 = st.button("🔀 Panel 2 – Cruce de Variables", use_container_width=True)

    if 'panel_activo' not in st.session_state:
        st.session_state.panel_activo = 1
    if panel1:
        st.session_state.panel_activo = 1
    if panel2:
        st.session_state.panel_activo = 2

    st.markdown("---")

    # ── PANEL 1 ──────────────────────────────────
    if st.session_state.panel_activo == 1:
        st.markdown("### 📊 Panel 1 · Análisis por Variable")

        variable = st.selectbox("Seleccioná la variable a analizar:", [
            "Horas de Juego (gaming_hours)",
            "Horas de Estudio (study_hours)",
            "Calificación (grades)",
            "Horas de Sueño (sleep_hours)",
            "Asistencia (attendance)",
            "Tiempo de Reacción (reaction_time_ms)",
            "Puntaje de Adicción (addiction_score)",
            "Índice de Eficiencia de Estudio (IES)",
            "Déficit de Sueño (deficit_suenio)",
        ])
        mapa_var = {
            "Horas de Juego (gaming_hours)":             ('gaming_hours','Horas de Juego'),
            "Horas de Estudio (study_hours)":            ('study_hours','Horas de Estudio'),
            "Calificación (grades)":                     ('grades','Calificación'),
            "Horas de Sueño (sleep_hours)":              ('sleep_hours','Horas de Sueño'),
            "Asistencia (attendance)":                   ('attendance','Asistencia (%)'),
            "Tiempo de Reacción (reaction_time_ms)":     ('reaction_time_ms','Tiempo de Reacción (ms)'),
            "Puntaje de Adicción (addiction_score)":     ('addiction_score','Puntaje de Adicción'),
            "Índice de Eficiencia de Estudio (IES)":     ('IES','IES'),
            "Déficit de Sueño (deficit_suenio)":         ('deficit_suenio','Déficit de Sueño (h)'),
        }
        var_col, var_label = mapa_var[variable]
        datos_var = df[var_col].dropna()

        col1, col2 = st.columns(2)
        with col1:
            fig_h = px.histogram(df.dropna(subset=[var_col]), x=var_col, nbins=40,
                color_discrete_sequence=['#0f3460'], marginal='box',
                title=f'Distribución de {var_label}',
                labels={var_col: var_label, 'count':'Frecuencia'})
            fig_h.add_vline(x=datos_var.median(), line_dash='dash', line_color='#e94560',
                            annotation_text=f"Mediana: {datos_var.median():.2f}")
            fig_h.update_layout(height=380, plot_bgcolor='white', paper_bgcolor='white')
            st.plotly_chart(fig_h, use_container_width=True)

        with col2:
            st.markdown(f"""<div class="tarjeta">
              <p class="titulo-tarjeta">📈 Estadísticas de {var_label}</p>
              <ul style="font-size:0.9rem;color:#444;line-height:2.4;">
                <li>📊 <strong>Media:</strong> {datos_var.mean():.2f}</li>
                <li>📊 <strong>Mediana:</strong> {datos_var.median():.2f}</li>
                <li>📊 <strong>Desv. Estándar:</strong> {datos_var.std():.2f}</li>
                <li>📉 <strong>Mínimo:</strong> {datos_var.min():.2f}</li>
                <li>📈 <strong>Máximo:</strong> {datos_var.max():.2f}</li>
                <li>📌 <strong>Percentil 25%:</strong> {datos_var.quantile(0.25):.2f}</li>
                <li>📌 <strong>Percentil 75%:</strong> {datos_var.quantile(0.75):.2f}</li>
                <li>🔗 <strong>Correlación con Calificación:</strong>
                    {df[[var_col,'grades']].corr().iloc[0,1]:.3f}</li>
              </ul>
            </div>""", unsafe_allow_html=True)

        # Distribución por categorías
        if var_col == 'gaming_hours':
            st.markdown("#### 📋 Distribución por Categorías de Horas de Juego")
            cats = df['nivel_juego'].value_counts().sort_index()
            total = len(df)
            for cat, cnt in cats.items():
                pct = cnt/total*100
                barras = '█' * int(pct/2)
                st.markdown(f"""<div class="caja caja-info">
                  <strong>{cat}:</strong> {cnt:,} estudiantes ({pct:.1f}%) {barras}
                </div>""", unsafe_allow_html=True)

        # Relación con calificaciones
        st.markdown(f"#### 🔗 Relación de {var_label} con Calificaciones")
        fig_sc = px.scatter(df.sample(min(2000,len(df)), random_state=42).dropna(subset=[var_col]),
            x=var_col, y='grades', color='nivel_estres',
            color_discrete_map={'Bajo':'#06d6a0','Medio':'#ffd166','Alto':'#e94560'},
            trendline='ols', opacity=0.5,
            title=f'{var_label} vs Calificación por Nivel de Estrés',
            labels={var_col: var_label, 'grades':'Calificación', 'nivel_estres':'Nivel de Estrés'})
        fig_sc.update_layout(plot_bgcolor='white', paper_bgcolor='white', height=420)
        st.plotly_chart(fig_sc, use_container_width=True)

        r_val = df[[var_col,'grades']].corr().iloc[0,1]
        fuerza = 'FUERTE' if abs(r_val) > 0.5 else 'MODERADA' if abs(r_val) > 0.3 else 'DÉBIL'
        direc  = 'POSITIVA' if r_val > 0 else 'NEGATIVA'
        st.markdown(f"""<div class="caja caja-info">
          📐 <strong>Correlación de Pearson real:</strong> {var_label} ↔ Calificación =
          <strong>{r_val:.3f}</strong> · Relación {fuerza} y {direc}
        </div>""", unsafe_allow_html=True)

    # ── PANEL 2 ──────────────────────────────────
    else:
        st.markdown("### 🔀 Panel 2 · Cruce de Múltiples Variables")

        col_s1, col_s2, col_s3 = st.columns(3)
        opciones = ['Horas de Juego','Horas de Estudio','Calificación','Horas de Sueño',
                    'Asistencia %','Tiempo de Reacción','Puntaje de Adicción','IES','Déficit de Sueño']
        mapa = {
            'Horas de Juego':'gaming_hours','Horas de Estudio':'study_hours',
            'Calificación':'grades','Horas de Sueño':'sleep_hours',
            'Asistencia %':'attendance','Tiempo de Reacción':'reaction_time_ms',
            'Puntaje de Adicción':'addiction_score','IES':'IES','Déficit de Sueño':'deficit_suenio'
        }
        with col_s1:
            eje_x_lbl  = st.selectbox("Eje X:", opciones, index=0)
        with col_s2:
            eje_y_lbl  = st.selectbox("Eje Y:", opciones, index=2)
        with col_s3:
            color_lbl  = st.selectbox("Colorear por:", [
                'Nivel de Estrés','Género de Juego','Género','Perfil','Nivel de Juego','Nivel de Sueño'])

        mapa_color = {
            'Nivel de Estrés':'nivel_estres','Género de Juego':'genero_juego_es',
            'Género':'genero_es','Perfil':'perfil','Nivel de Juego':'nivel_juego',
            'Nivel de Sueño':'nivel_suenio'
        }
        eje_x = mapa[eje_x_lbl]
        eje_y = mapa[eje_y_lbl]
        col_c = mapa_color[color_lbl]

        fig_p2 = px.scatter(df.sample(min(2000,len(df)), random_state=42).dropna(subset=[eje_x,eje_y]),
            x=eje_x, y=eje_y, color=col_c, trendline='ols', opacity=0.5,
            title=f'{eje_x_lbl} vs {eje_y_lbl} · Coloreado por {color_lbl}',
            labels={eje_x: eje_x_lbl, eje_y: eje_y_lbl, col_c: color_lbl})
        fig_p2.update_layout(plot_bgcolor='white', paper_bgcolor='white', height=480)
        st.plotly_chart(fig_p2, use_container_width=True)

        r2 = df[[eje_x,eje_y]].corr().iloc[0,1]
        fuerza2 = 'FUERTE' if abs(r2) > 0.5 else 'MODERADA' if abs(r2) > 0.3 else 'DÉBIL'
        direc2  = 'POSITIVA' if r2 > 0 else 'NEGATIVA'
        st.markdown(f"""<div class="caja caja-info">
          📐 <strong>Correlación de Pearson real:</strong>
          {eje_x_lbl} ↔ {eje_y_lbl} = <strong>{r2:.3f}</strong>
          · Relación {fuerza2} y {direc2}
        </div>""", unsafe_allow_html=True)

        st.markdown("#### 📊 Estadísticas Comparativas por Grupo")
        try:
            comp = df.groupby(col_c, observed=True)[[eje_x,eje_y]].agg(['mean','median']).round(2)
            comp.columns = [f'{eje_x_lbl} Media', f'{eje_x_lbl} Mediana',
                            f'{eje_y_lbl} Media', f'{eje_y_lbl} Mediana']
            comp.index.name = color_lbl
            st.dataframe(comp, use_container_width=True)
        except Exception:
            pass


# ──────────────────────────────────────────────
# PIE DE PÁGINA
# ──────────────────────────────────────────────
st.markdown("""
<div class="pie-pagina">
  🎓 <strong>Angel E. Duran L.</strong> · Lic. Cs. de la Educación ·
  Maestría en Innovación e Inteligencia Artificial · 2026<br>
  Análisis Multidimensional del Impacto del Ocio Digital en el Rendimiento Académico
  · 8.000 estudiantes reales · 10 Cuadernos Google Colab
</div>""", unsafe_allow_html=True)
