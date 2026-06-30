import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="FIFA WC 2026 · Player Intelligence",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Global styles ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;700&family=Space+Grotesk:wght@400;600;700&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }

.stApp { background: #0b0f1a; color: #e8ecf0; }

[data-testid="stSidebar"] { background: #111827 !important; border-right: 1px solid #1e2a3a; }
[data-testid="stSidebar"] * { color: #cbd5e1 !important; }
[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] .stSlider label {
    color: #94a3b8 !important; font-size: 0.78rem !important;
    letter-spacing: 0.06em; text-transform: uppercase;
}

.metric-card {
    background: linear-gradient(135deg, #131d2e 0%, #0d1520 100%);
    border: 1px solid #1e3050; border-radius: 12px;
    padding: 18px 20px; text-align: center;
}
.metric-label { font-size: 0.72rem; color: #64748b; text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 4px; }
.metric-value { font-family: 'Space Grotesk', sans-serif; font-size: 1.9rem; font-weight: 700; color: #38bdf8; line-height: 1.1; }
.metric-sub   { font-size: 0.72rem; color: #475569; margin-top: 2px; }

.tier-elite   { background:#16a34a22; color:#4ade80; border:1px solid #16a34a55; border-radius:20px; padding:4px 14px; font-size:0.82rem; font-weight:600; display:inline-block; }
.tier-good    { background:#d9770622; color:#fb923c; border:1px solid #d9770655; border-radius:20px; padding:4px 14px; font-size:0.82rem; font-weight:600; display:inline-block; }
.tier-average { background:#71717a22; color:#a1a1aa; border:1px solid #71717a55; border-radius:20px; padding:4px 14px; font-size:0.82rem; font-weight:600; display:inline-block; }

.section-head {
    font-family: 'Space Grotesk', sans-serif; font-size: 1.05rem; font-weight: 600;
    color: #94a3b8; text-transform: uppercase; letter-spacing: 0.1em;
    border-bottom: 1px solid #1e2a3a; padding-bottom: 8px; margin: 24px 0 14px 0;
}

.player-card {
    background: #111827; border: 1px solid #1e3050; border-radius: 10px;
    padding: 12px 16px; margin-bottom: 8px;
    display: flex; justify-content: space-between; align-items: center;
}
.player-card-name   { font-weight: 600; color: #e2e8f0; font-size: 0.92rem; }
.player-card-pos    { font-size: 0.75rem; color: #64748b; }
.player-card-rating { font-family: 'Space Grotesk', sans-serif; font-size: 1.1rem; font-weight:700; color: #38bdf8; }

.weakness-pill {
    background: #7c3aed22; border: 1px solid #7c3aed55; color: #a78bfa;
    border-radius: 20px; padding: 4px 14px; font-size: 0.82rem; font-weight: 600; display: inline-block;
}

#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }

.stTabs [data-baseweb="tab-list"] { background: #111827; border-radius: 10px; padding: 4px; gap: 4px; }
.stTabs [data-baseweb="tab"] { background: transparent; color: #64748b; border-radius: 8px; font-size: 0.85rem; font-weight: 500; }
.stTabs [aria-selected="true"] { background: #1e3050 !important; color: #38bdf8 !important; }
</style>
""", unsafe_allow_html=True)


# ── Constants ──────────────────────────────────────────────────────────────────
FEATURES = ['offensive_contribution', 'creativity_score', 'defensive_contribution', 'stamina_score']


# ── Loaders ────────────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    return pd.read_csv("cleaned_player_performance.csv")

@st.cache_resource
def load_models():
    rf      = joblib.load("models/random_forest.pkl")
    encoder = joblib.load("models/label_encoder.pkl")
    knn_m   = joblib.load("models/knn_model.pkl")
    scaler  = joblib.load("models/scaler.pkl")
    return rf, encoder, knn_m, scaler


# ── Helpers ────────────────────────────────────────────────────────────────────
def get_primary_weakness(off, cre, dfn, sta):
    scores = {'Attack': off, 'Creativity': cre, 'Defense': dfn, 'Fitness': sta}
    return min(scores, key=scores.get)

def tier_badge(label):
    cls = {"Elite": "tier-elite", "Good": "tier-good", "Average": "tier-average"}.get(label, "tier-average")
    return f'<span class="{cls}">⬡ {label}</span>'

def radar_chart(values, labels, title="", color="#38bdf8"):
    N = len(labels)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]
    vals = list(values) + [values[0]]
    fig, ax = plt.subplots(figsize=(3.8, 3.8), subplot_kw=dict(polar=True))
    fig.patch.set_facecolor('#0b0f1a')
    ax.set_facecolor('#111827')
    ax.plot(angles, vals, color=color, linewidth=2)
    ax.fill(angles, vals, color=color, alpha=0.18)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, color='#94a3b8', fontsize=8)
    ax.set_yticklabels([])
    ax.set_ylim(0, 100)
    ax.grid(color='#1e2a3a', linewidth=0.8)
    ax.spines['polar'].set_color('#1e2a3a')
    if title:
        ax.set_title(title, color='#e2e8f0', fontsize=9, pad=10)
    return fig

def hbar_chart(categories, values):
    fig, ax = plt.subplots(figsize=(5, 2.4))
    fig.patch.set_facecolor('#0b0f1a')
    ax.set_facecolor('#111827')
    bar_colors = ['#38bdf8' if v == max(values) else '#1e3050' for v in values]
    bars = ax.barh(categories, values, color=bar_colors, height=0.55, edgecolor='none')
    ax.set_xlim(0, 105)
    ax.tick_params(colors='#94a3b8', labelsize=8)
    for spine in ax.spines.values():
        spine.set_color('#1e2a3a')
    for bar, val in zip(bars, values):
        ax.text(val + 1.5, bar.get_y() + bar.get_height()/2,
                f"{val:.1f}", va='center', color='#94a3b8', fontsize=7.5)
    fig.tight_layout()
    return fig

def kpi_card(col, label, value, sub=""):
    col.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-sub">{sub}</div>
    </div>""", unsafe_allow_html=True)


# ── Load data ──────────────────────────────────────────────────────────────────
df = load_data()

try:
    rf, encoder, _, _ = load_models()
    models_loaded = True
except Exception as e:
    models_loaded = False

# Build local KNN from aggregated data
player_agg = df.groupby('player_name')[FEATURES].mean().reset_index()
sc_local   = StandardScaler()
X_knn      = sc_local.fit_transform(player_agg[FEATURES])
knn_local  = NearestNeighbors(n_neighbors=6)
knn_local.fit(X_knn)


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚽ FIFA WC 2026")
    st.markdown("**Player Intelligence Hub**")
    st.markdown("---")

    players = sorted(df['player_name'].unique())
    selected = st.selectbox("Select Player", players)

    st.markdown("---")
    st.markdown("##### ⚙️ Manual Predict")
    st.caption("Simulate any hypothetical player profile.")
    manual = st.toggle("Enable manual input", value=False)

    if manual:
        m_off = st.slider("Offensive Contribution", 0, 100, 50)
        m_cre = st.slider("Creativity Score",       0, 100, 50)
        m_def = st.slider("Defensive Contribution", 0, 100, 50)
        m_sta = st.slider("Stamina Score",           0, 100, 50)
    else:
        m_off = m_cre = m_def = m_sta = 0

    st.markdown("---")
    st.caption("FIFA World Cup 2026 · Player Performance Dataset")


# ── Resolve active values ──────────────────────────────────────────────────────
player_rows = df[df['player_name'] == selected]
p = player_rows.mean(numeric_only=True)

if manual:
    off_v, cre_v, def_v, sta_v = m_off, m_cre, m_def, m_sta
    display_name = "Custom Profile"
    position, age, foot = "—", "—", "—"
else:
    off_v = p['offensive_contribution']
    cre_v = p['creativity_score']
    def_v = p['defensive_contribution']
    sta_v = p['stamina_score']
    display_name = selected
    position = player_rows['position'].mode()[0] if not player_rows.empty else "—"
    age      = int(p['age'])
    foot     = player_rows['preferred_foot'].mode()[0] if not player_rows.empty else "—"

feat_vals = np.array([[off_v, cre_v, def_v, sta_v]])
weakness  = get_primary_weakness(off_v, cre_v, def_v, sta_v)

# Tier prediction
if models_loaded:
    tier_enc    = rf.predict(feat_vals)[0]
    tier_label  = encoder.inverse_transform([tier_enc])[0]
    tier_proba  = rf.predict_proba(feat_vals)[0]
    tier_classes= encoder.classes_
else:
    tier_label, tier_proba, tier_classes = "N/A", [], []


# ── Page header ────────────────────────────────────────────────────────────────
hc1, hc2 = st.columns([3, 1])
with hc1:
    st.markdown(f"""
    <h1 style="font-family:'Space Grotesk',sans-serif;font-size:2rem;font-weight:700;
               color:#e2e8f0;margin-bottom:4px;">{display_name}</h1>
    <p style="color:#64748b;font-size:0.88rem;margin:0;">
        {position} &nbsp;·&nbsp; Age {age} &nbsp;·&nbsp; {foot} foot
    </p>""", unsafe_allow_html=True)
with hc2:
    if models_loaded:
        st.markdown(f"""
        <div style="text-align:right;padding-top:8px;">
            <div style="font-size:.72rem;color:#64748b;text-transform:uppercase;letter-spacing:.08em;">Predicted Tier</div>
            <div style="margin-top:6px;">{tier_badge(tier_label)}</div>
        </div>""", unsafe_allow_html=True)

st.markdown("---")

# ── KPI strip ─────────────────────────────────────────────────────────────────
k1, k2, k3, k4, k5 = st.columns(5)
kpi_card(k1, "Player Rating",    f"{p['player_rating']:.1f}",       "out of 10")
kpi_card(k2, "Performance",      f"{p['performance_score']:.1f}",   "overall score")
kpi_card(k3, "Tournament Rating",f"{p['tournament_rating']:.1f}",   "WC 2026")
kpi_card(k4, "Goals (WC)",       f"{int(p['total_goals_tournament'])}", "tournament")
kpi_card(k5, "Assists (WC)",     f"{int(p['total_assists_tournament'])}", "tournament")

st.markdown("<br>", unsafe_allow_html=True)


# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(["📊 Profile", "🎯 Prediction", "🔁 Similar Players", "📋 Full Stats"])


# ─── TAB 1 · Profile ──────────────────────────────────────────────────────────
with tab1:
    c1, c2 = st.columns(2)

    with c1:
        st.markdown('<div class="section-head">Attribute Radar</div>', unsafe_allow_html=True)
        r_vals = [off_v, cre_v, def_v, sta_v,
                  p['possession_impact'] if not manual else 50,
                  p['pressure_resistance'] if not manual else 50]
        st.pyplot(radar_chart(r_vals, ["Offensive","Creativity","Defensive","Stamina","Possession","Pressure"]),
                  use_container_width=False)

    with c2:
        st.markdown('<div class="section-head">Core Scores</div>', unsafe_allow_html=True)
        st.pyplot(hbar_chart(["Offensive","Creativity","Defensive","Stamina"],
                              [off_v, cre_v, def_v, sta_v]), use_container_width=True)

        st.markdown('<div class="section-head">Primary Weakness</div>', unsafe_allow_html=True)
        st.markdown(f'<span class="weakness-pill">⚠ {weakness}</span>', unsafe_allow_html=True)
        st.caption("The attribute with the lowest score — the area most in need of development.")

    if not manual:
        st.markdown('<div class="section-head">Physical Profile</div>', unsafe_allow_html=True)
        pc1, pc2, pc3, pc4 = st.columns(4)
        kpi_card(pc1, "Top Speed",        f"{p['top_speed_kmh']:.1f}",      "km/h")
        kpi_card(pc2, "Dist / Match",     f"{p['distance_covered_km']:.1f}","km")
        kpi_card(pc3, "Sprint Distance",  f"{p['sprint_distance_km']:.1f}", "km")
        kpi_card(pc4, "Stamina Score",    f"{p['stamina_score']:.1f}",      "/ 100")


# ─── TAB 2 · Prediction ───────────────────────────────────────────────────────
with tab2:
    st.markdown('<div class="section-head">Player Tier Prediction · Random Forest</div>', unsafe_allow_html=True)

    if not models_loaded:
        st.warning("Place `random_forest.pkl` and `label_encoder.pkl` in the same folder as this script.")
    else:
        p1, p2 = st.columns(2)

        with p1:
            st.markdown(f"""
            <div style="background:#111827;border:1px solid #1e3050;border-radius:12px;padding:24px;text-align:center;">
                <div style="font-size:.72rem;color:#64748b;text-transform:uppercase;letter-spacing:.08em;margin-bottom:10px;">Predicted Tier</div>
                {tier_badge(tier_label)}
                <div style="margin-top:20px;font-size:.72rem;color:#64748b;margin-bottom:8px;">Model Confidence</div>
            """, unsafe_allow_html=True)

            for cls, prob in zip(tier_classes, tier_proba):
                bar_col = "#38bdf8" if cls == tier_label else "#1e3050"
                st.markdown(f"""
                <div style="display:flex;align-items:center;gap:10px;margin-bottom:8px;">
                    <span style="font-size:.8rem;color:#94a3b8;width:60px;">{cls}</span>
                    <div style="flex:1;background:#0b0f1a;border-radius:4px;height:8px;">
                        <div style="width:{prob*100:.1f}%;background:{bar_col};height:8px;border-radius:4px;"></div>
                    </div>
                    <span style="font-size:.8rem;color:#64748b;width:38px;">{prob*100:.1f}%</span>
                </div>""", unsafe_allow_html=True)

            st.markdown("</div>", unsafe_allow_html=True)

        with p2:
            st.markdown('<div class="section-head">What drives this prediction</div>', unsafe_allow_html=True)
            feat_labels = ["Offensive Contribution", "Creativity Score", "Defensive Contribution", "Stamina Score"]
            for fname, fval in zip(feat_labels, feat_vals[0]):
                col_v = "#38bdf8" if fval >= 70 else ("#fb923c" if fval >= 40 else "#f87171")
                st.markdown(f"""
                <div style="margin-bottom:12px;">
                    <div style="display:flex;justify-content:space-between;margin-bottom:4px;">
                        <span style="font-size:.82rem;color:#94a3b8;">{fname}</span>
                        <span style="font-size:.82rem;color:{col_v};font-weight:600;">{fval:.1f}</span>
                    </div>
                    <div style="background:#0b0f1a;border-radius:4px;height:6px;">
                        <div style="width:{int(fval)}%;background:{col_v};height:6px;border-radius:4px;"></div>
                    </div>
                </div>""", unsafe_allow_html=True)

            st.markdown("""
            <div style="margin-top:16px;padding:14px;background:#0b0f1a;border-radius:8px;font-size:.8rem;color:#64748b;line-height:1.6;">
                Tier thresholds (avg of 4 core scores):<br>
                <b style="color:#a1a1aa">Average</b> 0–40 &nbsp;·&nbsp;
                <b style="color:#fb923c">Good</b> 40–70 &nbsp;·&nbsp;
                <b style="color:#4ade80">Elite</b> 70–100
            </div>""", unsafe_allow_html=True)


# ─── TAB 3 · Similar Players ──────────────────────────────────────────────────
with tab3:
    st.markdown('<div class="section-head">5 Most Similar Players · KNN</div>', unsafe_allow_html=True)

    if manual:
        query_vec = sc_local.transform([[m_off, m_cre, m_def, m_sta]])
        _, indices = knn_local.kneighbors(query_vec)
        sim_idxs = indices[0][:5]
    else:
        row = player_agg[player_agg['player_name'] == selected]
        if row.empty:
            st.info("Player not found in aggregated data.")
            st.stop()
        q_idx = row.index[0]
        _, indices = knn_local.kneighbors(X_knn[q_idx].reshape(1, -1))
        sim_idxs = indices[0][1:6]   # exclude self

    sc1, sc2 = st.columns(2)
    for i, idx in enumerate(sim_idxs):
        sname = player_agg.iloc[idx]['player_name']
        srows = df[df['player_name'] == sname]
        sp    = srows.mean(numeric_only=True)
        spos  = srows['position'].mode()[0] if not srows.empty else "—"
        (sc1 if i % 2 == 0 else sc2).markdown(f"""
        <div class="player-card">
            <div>
                <div class="player-card-name">{sname}</div>
                <div class="player-card-pos">{spos} · Rating {sp['player_rating']:.1f}</div>
            </div>
            <div class="player-card-rating">{sp['performance_score']:.0f}</div>
        </div>""", unsafe_allow_html=True)

    # Radar comparison vs nearest match
    if not manual and len(sim_idxs) > 0:
        st.markdown('<div class="section-head">Radar — Selected vs Nearest Match</div>', unsafe_allow_html=True)
        sname2 = player_agg.iloc[sim_idxs[0]]['player_name']
        sp2    = df[df['player_name'] == sname2].mean(numeric_only=True)

        rc1, rc2 = st.columns(2)
        rv_labels = ["Off","Cre","Def","Sta","Pos","Pre"]
        with rc1:
            rv1 = [p['offensive_contribution'], p['creativity_score'], p['defensive_contribution'],
                   p['stamina_score'], p['possession_impact'], p['pressure_resistance']]
            st.pyplot(radar_chart(rv1, rv_labels, title=selected, color="#38bdf8"), use_container_width=False)
        with rc2:
            rv2 = [sp2['offensive_contribution'], sp2['creativity_score'], sp2['defensive_contribution'],
                   sp2['stamina_score'], sp2['possession_impact'], sp2['pressure_resistance']]
            st.pyplot(radar_chart(rv2, rv_labels, title=sname2, color="#a78bfa"), use_container_width=False)


# ─── TAB 4 · Full Stats ───────────────────────────────────────────────────────
with tab4:
    st.markdown('<div class="section-head">Match-level Records</div>', unsafe_allow_html=True)

    if manual:
        st.info("Manual mode is active — no match data to display.")
    else:
        show_cols = [
            'minutes_played','goals','assists','shots','shots_on_target',
            'tackles','interceptions','clearances',
            'offensive_contribution','creativity_score',
            'defensive_contribution','stamina_score',
            'player_rating','performance_score',
        ]
        available = [c for c in show_cols if c in player_rows.columns]
        st.dataframe(
            player_rows[available].reset_index(drop=True).style.format("{:.1f}", na_rep="—"),
            use_container_width=True, height=340,
        )
        st.download_button(
            "⬇ Download player CSV",
            data=player_rows.to_csv(index=False).encode(),
            file_name=f"{selected.replace(' ','_')}_stats.csv",
            mime="text/csv",
        )
