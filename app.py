"""
ITE Nomogram Dashboard — Python Shiny App
==========================================
Upload ITE roster spreadsheets (any year) and view predicted ABIM board
pass probabilities based on McDonald et al. 2020 (Academic Medicine).

Deploy to Posit Connect Cloud with:
    rsconnect deploy shiny . --title "ITE Nomogram Dashboard"

Requires: shiny, pandas, openpyxl, plotly, numpy, libsass
"""

import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from shiny import App, Inputs, Outputs, Session, reactive, render, ui

# Directory where app.py lives (works locally and on Posit Connect)
APP_DIR = Path(__file__).parent


# =============================================================================
# NOMOGRAM MODEL — McDonald et al. 2020
# =============================================================================
NOMOGRAM_PARAMS = {
    1: {"b0": -7.0641, "b1": 0.1811},
    2: {"b0": -8.1445, "b1": 0.1733},
    3: {"b0": -11.9491, "b1": 0.2173},
}

RISK_THRESHOLDS = {"high": 0.50, "intermediate": 0.90}
RISK_COLORS = {
    "High Risk":         "#d32f2f",
    "Intermediate Risk": "#e65100",
    "Low Risk":          "#2e7d32",
}
PGY_COLORS = {1: "#43A047", 2: "#FB8C00", 3: "#1E88E5"}
PGY_DASH   = {1: "solid",   2: "dash",    3: "dot"}

# =============================================================================
# CUSTOM CSS
# =============================================================================
APP_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

body, .shiny-frame, button, select, input {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}

/* ---- Custom header bar (replaces Bootstrap navbar) ---- */
#app-header {
  background: #1a3a5c;
  border-bottom: 4px solid #f0c040;
  box-shadow: 0 3px 14px rgba(0,0,0,0.3);
  display: flex;
  align-items: center;
  padding: 0 24px;
  height: 56px;
  position: sticky;
  top: 0;
  z-index: 1000;
}
#app-header .app-title {
  color: #ffffff;
  font-weight: 700;
  font-size: 1.08em;
  margin-right: 32px;
  white-space: nowrap;
  letter-spacing: -0.01em;
}
#app-header .tab-btn {
  background: none;
  border: none;
  border-bottom: 3px solid transparent;
  color: rgba(255,255,255,0.65);
  font-family: 'Inter', sans-serif;
  font-size: 0.95em;
  font-weight: 600;
  padding: 0 18px;
  height: 56px;
  cursor: pointer;
  transition: color 0.15s, border-color 0.15s, background 0.15s;
  white-space: nowrap;
}
#app-header .tab-btn:hover {
  color: #ffffff;
  background: rgba(255,255,255,0.08);
  border-bottom-color: rgba(240,192,64,0.5);
}
#app-header .tab-btn.active {
  color: #ffffff;
  font-weight: 700;
  background: rgba(255,255,255,0.12);
  border-bottom-color: #f0c040;
}
/* Page body sits directly below header, no extra top margin */
#app-body { background: #eef2f7; min-height: calc(100vh - 56px); }

/* ---- Page background ---- */
.tab-content, .container-fluid { background: #eef2f7; }

/* ---- Sidebar ---- */
.bslib-sidebar-layout > .sidebar {
  background: white !important;
  border-right: 1px solid #dde3ec;
  padding: 20px 16px !important;
}
.sidebar .form-label { font-weight: 600; font-size: 0.82em; color: #4a5568; text-transform: uppercase; letter-spacing: 0.04em; }
.sidebar .form-select, .sidebar .form-control { border-radius: 6px; border-color: #cbd5e0; font-size: 0.9em; }

/* ---- Section card ---- */
.section-card {
  background: white;
  border-radius: 12px;
  padding: 22px 24px;
  box-shadow: 0 1px 4px rgba(0,0,0,0.07), 0 4px 12px rgba(0,0,0,0.04);
  margin-bottom: 18px;
}
.section-card .section-title {
  color: #2F5496;
  font-weight: 600;
  font-size: 1em;
  margin-bottom: 14px;
  padding-bottom: 10px;
  border-bottom: 2px solid #eef2f7;
  display: flex;
  align-items: center;
  gap: 8px;
}

/* ---- KPI cards ---- */
.kpi-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
  gap: 12px;
  margin-bottom: 18px;
}
.kpi-card {
  background: white;
  border-radius: 10px;
  padding: 16px 12px;
  box-shadow: 0 2px 8px rgba(0,0,0,0.07);
  border-left: 5px solid #2F5496;
  text-align: center;
  transition: transform 0.15s ease, box-shadow 0.15s ease;
}
.kpi-card:hover { transform: translateY(-2px); box-shadow: 0 5px 16px rgba(0,0,0,0.11); }
.kpi-card .kpi-value { font-size: 1.75em; font-weight: 700; line-height: 1.1; color: #2F5496; }
.kpi-card .kpi-label { font-size: 0.72em; color: #888; text-transform: uppercase; letter-spacing: 0.06em; margin-top: 5px; }
.kpi-card.kpi-high    { border-left-color: #d32f2f; } .kpi-card.kpi-high .kpi-value    { color: #d32f2f; }
.kpi-card.kpi-intermed{ border-left-color: #e65100; } .kpi-card.kpi-intermed .kpi-value{ color: #e65100; }
.kpi-card.kpi-low     { border-left-color: #2e7d32; } .kpi-card.kpi-low .kpi-value     { color: #2e7d32; }
.kpi-card.kpi-fail    { border-left-color: #b71c1c; } .kpi-card.kpi-fail .kpi-value    { color: #b71c1c; }

/* ---- Resident calc cards ---- */
.res-card-grid { display: flex; gap: 14px; flex-wrap: wrap; margin-bottom: 18px; }
.res-card {
  background: white;
  border-radius: 10px;
  padding: 20px 18px;
  box-shadow: 0 2px 8px rgba(0,0,0,0.07);
  text-align: center;
  min-width: 170px;
  flex: 1;
  border-top: 5px solid #2F5496;
  transition: transform 0.15s ease;
}
.res-card:hover { transform: translateY(-2px); }
.res-card.rc-high  { border-top-color: #d32f2f; }
.res-card.rc-intermed { border-top-color: #e65100; }
.res-card.rc-low   { border-top-color: #2e7d32; }
.res-card .rc-pgy  { font-size: 0.75em; font-weight: 600; color: #aaa; text-transform: uppercase; letter-spacing: 0.06em; }
.res-card .rc-year { font-size: 0.9em; font-weight: 600; color: #2F5496; margin-bottom: 6px; }
.res-card .rc-pct  { font-size: 2.1em; font-weight: 700; color: #2F5496; line-height: 1; }
.res-card .rc-pct-label { font-size: 0.72em; color: #aaa; margin-bottom: 10px; }
.res-card .rc-prob { font-size: 1.4em; font-weight: 700; }
.res-card .rc-risk { font-size: 0.8em; font-weight: 600; margin-top: 2px; }
.res-card .rc-desc { font-size: 0.72em; color: #777; margin-top: 6px; line-height: 1.4; }

/* ---- Risk badge ---- */
.badge-risk { display: inline-block; padding: 3px 9px; border-radius: 12px; font-size: 0.78em; font-weight: 600; }
.badge-high     { background: #ffebee; color: #c62828; }
.badge-intermed { background: #fff3e0; color: #bf360c; }
.badge-low      { background: #e8f5e9; color: #1b5e20; }

/* ---- ITE table ---- */
.ite-table { width: 100%; border-collapse: collapse; font-size: 0.875em; }
.ite-table thead th {
  background: #2F5496; color: white; padding: 10px 12px;
  font-weight: 500; text-align: left; white-space: nowrap;
}
.ite-table tbody td { padding: 8px 12px; border-bottom: 1px solid #eef2f7; }
.ite-table tbody tr:hover td { background: #f5f8ff !important; }
.ite-table tbody tr.tr-high  td { background: #fff5f5; }
.ite-table tbody tr.tr-intermed td { background: #fff9f5; }
.ite-table tbody tr.tr-low   td { background: #f5fbf5; }

/* ---- Welcome screen ---- */
.welcome-banner {
  background: linear-gradient(135deg, #1a3a5c, #2F5496);
  border-radius: 12px;
  padding: 36px 40px;
  color: white;
  margin-bottom: 20px;
  text-align: center;
}
.welcome-banner h2 { font-weight: 700; margin-bottom: 8px; }
.welcome-banner p  { opacity: 0.85; font-size: 0.95em; margin: 0; }
.step-card {
  background: white;
  border-radius: 10px;
  padding: 20px;
  box-shadow: 0 2px 8px rgba(0,0,0,0.07);
  text-align: center;
  flex: 1;
  min-width: 190px;
}
.step-num {
  width: 38px; height: 38px; border-radius: 50%;
  background: linear-gradient(135deg, #1a3a5c, #2F5496);
  color: white; font-weight: 700; font-size: 1em;
  display: flex; align-items: center; justify-content: center;
  margin: 0 auto 10px;
}
.step-card h5 { color: #2F5496; font-weight: 600; margin-bottom: 6px; font-size: 0.95em; }
.step-card p  { font-size: 0.82em; color: #777; margin: 0; line-height: 1.5; }
.status-pill {
  display: inline-flex; align-items: center; gap: 6px;
  background: #e8f5e9; color: #2e7d32;
  padding: 6px 14px; border-radius: 20px; font-size: 0.85em; font-weight: 600;
  margin-top: 8px;
}
"""

# =============================================================================
# MODEL HELPERS
# =============================================================================
def pass_probability(pct_correct, pgy):
    if pd.isna(pct_correct) or pd.isna(pgy):
        return np.nan
    pgy = max(1, min(3, int(pgy)))
    p = NOMOGRAM_PARAMS[pgy]
    z = p["b0"] + p["b1"] * pct_correct
    return 1.0 / (1.0 + math.exp(-z))


def classify_risk(prob):
    if pd.isna(prob):
        return None
    if prob < RISK_THRESHOLDS["high"]:
        return "High Risk"
    elif prob < RISK_THRESHOLDS["intermediate"]:
        return "Intermediate Risk"
    return "Low Risk"


def risk_color(prob):
    return RISK_COLORS.get(classify_risk(prob), "#999")


def risk_badge_class(risk_label):
    if risk_label == "High Risk":         return "badge-risk badge-high"
    if risk_label == "Intermediate Risk": return "badge-risk badge-intermed"
    return "badge-risk badge-low"


def risk_row_class(risk_label):
    if risk_label == "High Risk":         return "tr-high"
    if risk_label == "Intermediate Risk": return "tr-intermed"
    return "tr-low"


def nomogram_curves():
    rows = []
    for pgy in [1, 2, 3]:
        for pct in range(20, 101):
            rows.append({"pct": pct, "pgy": pgy, "prob": pass_probability(pct, pgy)})
    return pd.DataFrame(rows)


# =============================================================================
# FILE PROCESSING
# =============================================================================
def process_uploaded_file(file_path, file_name):
    df = pd.read_excel(file_path)
    match = re.search(r"(20\d{2})", file_name)
    exam_year = int(match.group()) if match else None
    # Drop rows missing required fields, then clean names
    df = df.dropna(subset=["ID"]).copy()
    df["ID"] = df["ID"].astype(int)
    # Normalize the Name column: strip whitespace, drop blanks/NaN
    df["Name"] = df["Name"].astype(str).str.strip()
    df = df[df["Name"].notna() & (df["Name"] != "") & (df["Name"] != "nan")].copy()
    df["PGY"] = df["PGY"].astype(int)
    df["Exam_Year"] = exam_year
    df["Pct_Correct"] = pd.to_numeric(df["Total_Test_Percent_Correct"], errors="coerce")
    df["Percentile_Rank"] = pd.to_numeric(df["Total_Test_Percentile_Rank"], errors="coerce")
    df["Pass_Probability"] = df.apply(lambda r: pass_probability(r["Pct_Correct"], r["PGY"]), axis=1)
    df["Risk_Level"] = df["Pass_Probability"].apply(classify_risk)
    df["Grad_Class"] = df["Exam_Year"] + (3 - df["PGY"]) + 1
    return df[["ID","Name","Exam_Year","PGY","Pct_Correct","Percentile_Rank","Pass_Probability","Risk_Level","Grad_Class"]].reset_index(drop=True)


# =============================================================================
# DEMO DATA
# =============================================================================
# Mapping of year → bundled filename (relative to app dir)
_DEMO_FILES = {
    2023: "2023 Downloadable Roster with Score Results_ACP241365.xlsx",
    2024: "2024 Downloadable Roster with Score Results_ACP241365 (1).xlsx",
    2025: "2025 Downloadable Roster with Score Results_ACP241365-2.xlsx",
}


def load_demo_data() -> pd.DataFrame:
    """
    Build a fully synthetic demo cohort that mirrors what real uploaded data looks like:
    - 3 graduating classes of ~27 residents each
    - Each resident appears across multiple exam years with a consistent name and ID
    - Scores improve year-over-year (realistic trajectory)
    - Score distributions match the real program (mean ~64%, SD ~9%)
    Names are fictional (First Last format) so the Resident Calculator trajectory works.
    """
    return _build_demo_cohort()


# ---------------------------------------------------------------------------
# Fictional resident name pool — 81 unique names (27 per graduating class)
# ---------------------------------------------------------------------------
_CLASS_2025 = [
    ("Alex","Anderson"),("Blake","Bennett"),("Cameron","Chen"),
    ("Dana","Davis"),("Drew","Evans"),("Emery","Foster"),
    ("Finley","Garcia"),("Harper","Harris"),("Hayden","Ingram"),
    ("Jamie","James"),("Jordan","Kim"),("Kai","Lopez"),
    ("Kennedy","Miller"),("Lane","Nguyen"),("Logan","Okafor"),
    ("Morgan","Patel"),("Parker","Quinn"),("Peyton","Ramirez"),
    ("Quinn","Singh"),("Reese","Torres"),("Riley","Upton"),
    ("Rowan","Vargas"),("Sage","Walsh"),("Skyler","Xu"),
    ("Spencer","Yamada"),("Taylor","Zhao"),("Avery","Brooks"),
]
_CLASS_2026 = [
    ("Adrian","Alvarez"),("Bryn","Bailey"),("Casey","Burke"),
    ("Devon","Carroll"),("Ellis","Coleman"),("Frankie","Cooper"),
    ("Gray","Diaz"),("Hunter","Elliott"),("Indigo","Fleming"),
    ("Jesse","Grant"),("Kendall","Hayes"),("Lee","Hoffman"),
    ("Marley","Jensen"),("Noel","Kelley"),("Oakley","Leonard"),
    ("Phoenix","Marsh"),("River","Nash"),("Sawyer","Owen"),
    ("Sloane","Pierce"),("Tatum","Reed"),("Uma","Scott"),
    ("Vale","Simmons"),("Wren","Stanley"),("Xander","Sutton"),
    ("Yael","Vance"),("Zara","Warner"),("Ari","Yates"),
]
_CLASS_2027 = [
    ("Asher","Abbott"),("Bex","Barker"),("Cleo","Bishop"),
    ("Dani","Bowman"),("Echo","Chandler"),("Flynn","Craig"),
    ("Gem","Dalton"),("Harlow","Dean"),("Io","Eaton"),
    ("Jude","Farrell"),("Kit","Gibbs"),("Lux","Holt"),
    ("Mace","Irwin"),("Navy","Jarvis"),("Onyx","Knox"),
    ("Poet","Lawson"),("Quest","Malone"),("Rue","Norton"),
    ("Storm","Olsen"),("Teal","Preston"),("Uri","Rhodes"),
    ("Vex","Stanton"),("West","Tanner"),("Xia","Urban"),
    ("York","Vega"),("Zed","Wade"),("Beau","Xavier"),
]


def _build_demo_cohort() -> pd.DataFrame:
    """
    Creates three graduating classes (2025, 2026, 2027) and generates exam
    rows for every year each class would have sat the ITE (2023-2025).

    Class of 2025: PGY-1=2023, PGY-2=2024, PGY-3=2025  (full 3-year trajectory)
    Class of 2026: PGY-1=2024, PGY-2=2025               (2-year trajectory)
    Class of 2027: PGY-1=2025 only                       (1-year so far)

    Each resident has a unique name and a consistent ability level that produces
    realistic score improvement across PGY years. A small fraction of residents
    are intentionally lower-performing to populate all three risk categories.
    """
    rng = np.random.default_rng(seed=42)

    class_rosters = {
        2025: _CLASS_2025,
        2026: _CLASS_2026,
        2027: _CLASS_2027,
    }

    rows = []
    res_id_base = 6300000

    for grad_class, roster in class_rosters.items():
        N = len(roster)
        # Most residents are strong performers; a few are lower-ability
        n_struggle = max(3, int(N * 0.15))
        abilities = np.concatenate([
            rng.beta(6, 3, N - n_struggle),       # competent majority
            rng.uniform(0.05, 0.25, n_struggle),   # struggling minority → High/Intermediate Risk
        ])
        rng.shuffle(abilities)

        for idx, (first, last) in enumerate(roster):
            name = f"{first} {last}"
            res_id = res_id_base + (grad_class - 2025) * 100 + idx
            ability = abilities[idx]

            # exam_year = grad_class + pgy - 4
            exam_schedule = {
                pgy: grad_class + pgy - 4
                for pgy in [1, 2, 3]
                if 2023 <= (grad_class + pgy - 4) <= 2025
            }

            for pgy, exam_year in exam_schedule.items():
                # PGY-level means match real program (58/64/69)
                pgy_means = {1: 58, 2: 64, 3: 69}
                center = pgy_means[pgy] + (ability - 0.5) * 30
                pct = int(np.clip(rng.normal(center, 2.5), 38, 90))
                pct_rank = int(np.clip(
                    rng.normal((pct - 42) / 48 * 97 + 1, 7), 1, 99
                ))

                prob = pass_probability(pct, pgy)
                rows.append({
                    "ID":               res_id,
                    "Name":             name,
                    "Exam_Year":        exam_year,
                    "PGY":              pgy,
                    "Pct_Correct":      pct,
                    "Percentile_Rank":  pct_rank,
                    "Pass_Probability": prob,
                    "Risk_Level":       classify_risk(prob),
                    "Grad_Class":       grad_class,
                })

    df = pd.DataFrame(rows)
    return df.sort_values(["Exam_Year", "Grad_Class", "Name"]).reset_index(drop=True)


# =============================================================================
# PLOTLY HELPERS
# =============================================================================
CHART_FONT = dict(family="Inter, -apple-system, sans-serif", size=12, color="#333")

def _add_risk_zones(fig):
    """Add shaded risk zones and threshold lines."""
    fig.add_hrect(y0=0,   y1=0.5, fillcolor="rgba(211,47,47,0.06)",  line_width=0)
    fig.add_hrect(y0=0.5, y1=0.9, fillcolor="rgba(255,140,0,0.055)", line_width=0)
    # Threshold lines
    fig.add_hline(y=0.5, line=dict(color="#d32f2f", width=1.2, dash="dot"),
                  annotation_text="50% — High Risk boundary",
                  annotation_position="right", annotation_font_size=10,
                  annotation_font_color="#d32f2f")
    fig.add_hline(y=0.9, line=dict(color="#2e7d32", width=1.2, dash="dot"),
                  annotation_text="90% — Low Risk boundary",
                  annotation_position="right", annotation_font_size=10,
                  annotation_font_color="#2e7d32")
    return fig


def _base_layout(fig, title, height=460):
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#2F5496", family="Inter, sans-serif")),
        xaxis_title="ITE % Correct",
        yaxis_title="Probability of Passing ABIM",
        yaxis=dict(range=[0, 1.05], tickformat=".0%", gridcolor="#f0f4f8"),
        xaxis=dict(range=[20, 100], gridcolor="#f0f4f8"),
        template="plotly_white",
        height=height,
        font=CHART_FONT,
        paper_bgcolor="white",
        plot_bgcolor="white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
                    bgcolor="rgba(255,255,255,0.8)", borderwidth=0),
        margin=dict(t=65, b=55, r=110),
        hoverlabel=dict(bgcolor="white", bordercolor="#ccc", font_size=12, font_family="Inter"),
    )
    return fig


def make_nomogram_fig(df_subset=None, title="Predicted Probability of Passing ABIM"):
    curves = nomogram_curves()
    fig = go.Figure()
    _add_risk_zones(fig)

    for pgy in [1, 2, 3]:
        c = curves[curves["pgy"] == pgy]
        fig.add_trace(go.Scatter(
            x=c["pct"], y=c["prob"], mode="lines",
            name=f"PGY-{pgy}",
            line=dict(color=PGY_COLORS[pgy], width=2.5, dash=PGY_DASH[pgy]),
            hovertemplate=f"PGY-{pgy}: %{{x}}% correct → %{{y:.1%}} pass<extra></extra>",
        ))

    if df_subset is not None and len(df_subset) > 0:
        for risk_label, color in RISK_COLORS.items():
            sub = df_subset[df_subset["Risk_Level"] == risk_label]
            if len(sub) == 0:
                continue
            fig.add_trace(go.Scatter(
                x=sub["Pct_Correct"], y=sub["Pass_Probability"],
                mode="markers", name=risk_label,
                marker=dict(color=color, size=10, line=dict(width=1.5, color="white"),
                            symbol="circle"),
                text=sub["Name"],
                hovertemplate="%{text}<br>ITE: %{x}% → Pass: %{y:.1%}<extra></extra>",
            ))

    return _base_layout(fig, title)


def make_risk_bar_fig(df_subset):
    if df_subset is None or len(df_subset) == 0:
        return go.Figure()
    df_s = df_subset.sort_values("Pass_Probability", ascending=True)
    colors = [risk_color(p) for p in df_s["Pass_Probability"]]
    labels = [f"{n}  ({p:.0f}%)" for n, p in zip(df_s["Name"], df_s["Pct_Correct"])]
    fig = go.Figure(go.Bar(
        y=labels, x=df_s["Pass_Probability"], orientation="h",
        marker=dict(color=colors, line=dict(width=0)),
        text=[f"{p:.0%}" for p in df_s["Pass_Probability"]],
        textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: %{x:.1%}<extra></extra>",
    ))
    fig.add_vline(x=0.5, line=dict(color="#d32f2f", width=1.5, dash="dot"))
    fig.add_vline(x=0.9, line=dict(color="#2e7d32", width=1.5, dash="dot"))
    fig.update_layout(
        title=dict(text="Residents by Predicted Pass Probability",
                   font=dict(size=14, color="#2F5496", family="Inter, sans-serif")),
        xaxis=dict(title="Pass Probability", range=[0, 1.15], tickformat=".0%",
                   gridcolor="#f0f4f8"),
        yaxis=dict(gridcolor="#f0f4f8"),
        template="plotly_white",
        height=max(320, len(df_s) * 30 + 90),
        font=CHART_FONT,
        paper_bgcolor="white",
        plot_bgcolor="white",
        margin=dict(l=230, t=55, b=45, r=70),
        showlegend=False,
        hoverlabel=dict(bgcolor="white", bordercolor="#ccc", font_size=12),
    )
    return fig


def make_trajectory_fig(resident_df):
    if resident_df is None or len(resident_df) == 0:
        return go.Figure()
    df = resident_df.sort_values("PGY")
    colors = [risk_color(p) for p in df["Pass_Probability"]]
    fig = go.Figure()
    _add_risk_zones(fig)
    fig.add_trace(go.Scatter(
        x=df["PGY"], y=df["Pass_Probability"],
        mode="lines+markers+text",
        line=dict(color="#2F5496", width=2.5),
        marker=dict(size=14, color=colors, line=dict(width=2, color="white")),
        text=[f"{p:.0%}" for p in df["Pass_Probability"]],
        textposition="top center",
        textfont=dict(size=12, color="#333"),
        hovertemplate="PGY-%{x} (%{customdata[0]})<br>ITE: %{customdata[1]:.0f}%<br>Pass: %{y:.1%}<extra></extra>",
        customdata=list(zip(df["Exam_Year"], df["Pct_Correct"])),
    ))
    fig.update_layout(
        title=dict(text="Pass Probability Trajectory",
                   font=dict(size=14, color="#2F5496", family="Inter, sans-serif")),
        xaxis=dict(title="PGY Level", dtick=1, range=[0.5, 3.5],
                   tickvals=[1,2,3], ticktext=["PGY-1","PGY-2","PGY-3"],
                   gridcolor="#f0f4f8"),
        yaxis=dict(title="Pass Probability", range=[0, 1.12], tickformat=".0%",
                   gridcolor="#f0f4f8"),
        template="plotly_white", height=360, font=CHART_FONT,
        paper_bgcolor="white", plot_bgcolor="white", showlegend=False,
        margin=dict(t=55, b=55, r=110),
        hoverlabel=dict(bgcolor="white", bordercolor="#ccc", font_size=12),
    )
    return fig


# =============================================================================
# HTML HELPERS
# =============================================================================
def make_risk_table_html(df_display, col_order, col_labels):
    """Generate a styled risk-colored HTML table."""
    header = "".join(f"<th>{c}</th>" for c in col_labels)
    rows_html = []
    for _, row in df_display.iterrows():
        risk = row.get("Risk_Level", "")
        rc   = risk_row_class(risk)
        cells = []
        for col in col_order:
            val = row[col]
            if col == "Risk_Level":
                cells.append(f'<td><span class="{risk_badge_class(risk)}">{val}</span></td>')
            elif col == "Pass_Probability":
                cells.append(f'<td style="font-weight:600">{val}</td>')
            else:
                cells.append(f"<td>{val}</td>")
        rows_html.append(f'<tr class="{rc}">{"".join(cells)}</tr>')
    return (
        f'<div style="overflow-x:auto"><table class="ite-table">'
        f"<thead><tr>{header}</tr></thead>"
        f'<tbody>{"".join(rows_html)}</tbody>'
        f"</table></div>"
    )


def section(title, *content):
    """Wrap content in a styled section card."""
    return ui.div(
        ui.div(title, class_="section-title"),
        *content,
        class_="section-card",
    )


# =============================================================================
# UI — custom header + hidden navset (no Bootstrap navbar)
# =============================================================================

def _tab_btn(tab_id, label):
    """A plain <button> that switches the active tab."""
    return ui.tags.button(
        label,
        id=f"tab_btn_{tab_id}",
        class_="tab-btn",
        onclick=f"switchTab('{tab_id}')",
    )

_TAB_JS = """
function switchTab(id) {
  // Update button states
  document.querySelectorAll('.tab-btn').forEach(function(b) {
    b.classList.remove('active');
  });
  var btn = document.getElementById('tab_btn_' + id);
  if (btn) btn.classList.add('active');

  // Update panel visibility
  document.querySelectorAll('.tab-pane').forEach(function(p) {
    p.style.display = 'none';
  });
  var panel = document.getElementById('panel_' + id);
  if (panel) panel.style.display = 'block';
}
// Set first tab active on load
document.addEventListener('DOMContentLoaded', function() {
  switchTab('upload');
});
"""

def _tab_panel(tab_id, *content):
    """A div that acts as a tab panel."""
    return ui.div(
        *content,
        id=f"panel_{tab_id}",
        class_="tab-pane",
        style="display:none; padding:16px;",
    )

app_ui = ui.page_fluid(
    ui.head_content(
        ui.tags.style(APP_CSS),
        ui.tags.script(_TAB_JS),
    ),

    # ── Custom header ──────────────────────────────────────────────────────
    ui.div(
        ui.span("ITE Nomogram Dashboard", class_="app-title"),
        _tab_btn("upload",    "📁  Upload Data"),
        _tab_btn("dashboard", "📊  Program Dashboard"),
        _tab_btn("calc",      "🔍  Resident Calculator"),
        _tab_btn("about",     "ℹ️  About"),
        id="app-header",
    ),

    # ── Tab panels ─────────────────────────────────────────────────────────
    ui.div(
        # ---- Upload ----
        _tab_panel(
            "upload",
            ui.layout_sidebar(
                ui.sidebar(
                    ui.h5("Upload ITE Roster Files", style="color:#2F5496; font-weight:700; margin-bottom:10px;"),
                    ui.div(
                        ui.HTML("""
                        <p style="font-size:0.82em; color:#555; margin-bottom:8px; line-height:1.55;">
                          Upload the <strong>Downloadable Roster with Score Results</strong>
                          (.xlsx) files exported from the <strong>NBME portal</strong>.
                        </p>
                        <ul style="font-size:0.8em; color:#555; margin:0 0 8px 16px; line-height:1.7; padding:0;">
                          <li>Select <strong>one or more files at once</strong> — one per exam year is typical</li>
                          <li>The exam year is auto-detected from the filename (e.g. <em>2025</em>)</li>
                          <li>Any year works as long as the year appears in the filename</li>
                          <li>Uploading new files <strong>replaces</strong> any previously loaded data</li>
                        </ul>
                        """),
                        style="background:#f5f8ff; border-left:3px solid #2F5496; border-radius:6px; padding:10px 12px; margin-bottom:12px;",
                    ),
                    ui.input_file("file_upload", "Choose Excel File(s) (.xlsx)",
                                  accept=[".xlsx", ".xls"], multiple=True),
                    ui.hr(),
                    ui.p("Don't have your data yet?", style="font-size:0.82em; color:#777; margin-bottom:6px;"),
                    ui.input_action_button(
                        "load_demo", "Load Demo Data",
                        style=(
                            "width:100%; background:linear-gradient(135deg,#1a3a5c,#2F5496);"
                            "color:white; border:none; border-radius:6px; padding:9px 0;"
                            "font-weight:600; font-size:0.88em; cursor:pointer;"
                        ),
                    ),
                    ui.p(
                        "Loads anonymized sample data (2023–2025) so you can explore all features "
                        "before uploading your own files.",
                        style="font-size:0.75em; color:#999; margin-top:6px; line-height:1.45;",
                    ),
                    ui.hr(),
                    ui.output_ui("upload_status"),
                    width=310,
                ),
                ui.output_ui("upload_summary"),
            ),
        ),

        # ---- Dashboard ----
        _tab_panel(
            "dashboard",
            ui.layout_sidebar(
                ui.sidebar(
                    ui.h6("FILTERS", style="color:#2F5496; font-weight:700; letter-spacing:0.08em; margin-bottom:12px;"),
                    ui.input_select(
                        "dash_view", "View By",
                        {"year": "Exam Year", "class": "Graduating Class"},
                    ),
                    ui.panel_conditional(
                        "input.dash_view === 'class'",
                        ui.input_select("dash_class", "Graduating Class", {"": "— upload data first —"}),
                    ),
                    ui.panel_conditional(
                        "input.dash_view === 'year'",
                        ui.input_select("dash_year", "Exam Year", {"": "— upload data first —"}),
                        ui.input_select(
                            "dash_pgy", "PGY Level",
                            {"all": "All PGY", "1": "PGY-1", "2": "PGY-2", "3": "PGY-3"},
                        ),
                    ),
                    width=240,
                ),
                ui.output_ui("dash_kpis"),
                ui.output_ui("dash_nomogram"),
                ui.output_ui("dash_bar"),
                ui.output_ui("dash_table"),
            ),
        ),

        # ---- Calculator ----
        _tab_panel(
            "calc",
            ui.layout_sidebar(
                ui.sidebar(
                    ui.h6("SELECT RESIDENT", style="color:#2F5496; font-weight:700; letter-spacing:0.08em; margin-bottom:12px;"),
                    ui.input_select("calc_resident", "Resident", {"": "— upload data first —"}),
                    width=270,
                ),
                ui.output_ui("calc_cards"),
                ui.output_ui("calc_plots"),
                ui.output_ui("calc_table"),
            ),
        ),

        # ---- About ----
        _tab_panel(
            "about",
            ui.div(
                ui.div(
                    ui.h2("ITE Nomogram Dashboard", style="font-weight:700; margin-bottom:8px;"),
                    ui.p("Predict ABIM board pass probability from ACP ITE scores using the McDonald et al. 2020 nomogram."),
                    class_="welcome-banner",
                ),
                ui.div(
                    section(
                        "👤  About",
                        ui.HTML("""
                        <p style="margin-bottom:8px;">
                          Developed by <strong>Fred Buckhold, M.D.</strong><br>
                          Program Director — SSM Health Saint Louis University
                        </p>
                        <p style="color:#666; font-size:0.88em; margin-bottom:0;">
                          This tool is intended for <strong>informational use only</strong> and is designed
                          to support — not replace — program director judgment. Predictions are probabilistic
                          estimates based on historical cohort data and should be interpreted alongside other
                          clinical and academic information. Individual board exam outcomes depend on many
                          factors beyond ITE performance. No uploaded data is stored, transmitted, or retained
                          beyond the active browser session.
                        </p>
                        """),
                    ),
                    section(
                        "📐  Model Details",
                        ui.p("P(pass) = 1 / (1 + exp(−(b0 + b1 × ITE%)))", style="font-family:monospace; background:#f5f8ff; padding:8px 12px; border-radius:6px; margin-bottom:12px;"),
                        ui.HTML("""
                        <table class="ite-table" style="max-width:500px">
                          <thead><tr><th>PGY</th><th>Intercept (b0)</th><th>Slope (b1)</th><th>50% pass at ITE</th></tr></thead>
                          <tbody>
                            <tr><td>1</td><td>−7.0641</td><td>0.1811</td><td>39%</td></tr>
                            <tr><td>2</td><td>−8.1445</td><td>0.1733</td><td>47%</td></tr>
                            <tr><td>3</td><td>−11.9491</td><td>0.2173</td><td>55%</td></tr>
                          </tbody>
                        </table>"""),
                    ),
                    section(
                        "🎯  Risk Thresholds",
                        ui.HTML("""
                        <div style="display:flex; gap:12px; flex-wrap:wrap; margin-top:4px">
                          <div style="background:#ffebee; border-left:4px solid #d32f2f; padding:10px 14px; border-radius:6px; flex:1; min-width:150px">
                            <div style="font-weight:700; color:#c62828">High Risk</div>
                            <div style="color:#666; font-size:0.85em">Pass probability &lt; 50%</div>
                          </div>
                          <div style="background:#fff3e0; border-left:4px solid #e65100; padding:10px 14px; border-radius:6px; flex:1; min-width:150px">
                            <div style="font-weight:700; color:#bf360c">Intermediate Risk</div>
                            <div style="color:#666; font-size:0.85em">Pass probability 50–90%</div>
                          </div>
                          <div style="background:#e8f5e9; border-left:4px solid #2e7d32; padding:10px 14px; border-radius:6px; flex:1; min-width:150px">
                            <div style="font-weight:700; color:#1b5e20">Low Risk</div>
                            <div style="color:#666; font-size:0.85em">Pass probability ≥ 90%</div>
                          </div>
                        </div>"""),
                    ),
                    section(
                        "📄  Reference",
                        ui.p("McDonald FS, Jurich D, Engander NE, et al. Predicting ABIM Internal Medicine Certification Examination Pass Rates Using In-Training Examination Scores. ", ui.tags.em("Acad Med."), " 2020;95(9):1343–1348."),
                    ),
                    style="max-width:860px",
                ),
                style="padding:20px",
            ),
        ),

        id="app-body",
    ),

    # ── Footer ─────────────────────────────────────────────────────────────
    ui.div(
        ui.HTML(
            "Developed by <strong>Fred Buckhold, M.D.</strong>, Program Director — "
            "SSM Health Saint Louis University &nbsp;|&nbsp; "
            "Predictive model: McDonald et al. <em>Acad Med.</em> 2020;95(9):1343–1348 &nbsp;|&nbsp; "
            f"&copy; {2025} &nbsp;|&nbsp; "
            "For informational use only — not intended as clinical or legal advice."
        ),
        style=(
            "background:#1a3a5c; color:rgba(255,255,255,0.6); font-size:0.75em;"
            "padding:12px 24px; text-align:center; line-height:1.6;"
        ),
    ),
)


# =============================================================================
# SERVER
# =============================================================================
def server(input: Inputs, output: Outputs, session: Session):
    all_data = reactive.Value(pd.DataFrame())
    _using_demo = reactive.Value(False)

    @reactive.effect
    @reactive.event(input.file_upload)
    def _load_files():
        files = input.file_upload()
        if not files:
            return
        frames = []
        for f in files:
            try:
                frames.append(process_uploaded_file(f["datapath"], f["name"]))
            except Exception as e:
                ui.notification_show(f"Error reading {f['name']}: {e}", type="error", duration=8)
        if frames:
            combined = pd.concat(frames, ignore_index=True)
            # Clear demo flag first, then set real data once
            _using_demo.set(False)
            all_data.set(combined)
            ui.notification_show(
                f"✓ Loaded {len(frames)} file(s) — {combined['ID'].nunique()} residents",
                type="message", duration=4,
            )

    @reactive.effect
    @reactive.event(input.load_demo)
    def _load_demo():
        demo = load_demo_data()
        if demo.empty:
            ui.notification_show("Could not generate demo data.", type="error", duration=6)
            return
        _using_demo.set(True)
        all_data.set(demo)
        ui.notification_show(
            f"✓ Demo data loaded — {demo['ID'].nunique()} anonymized residents (2023–2025)",
            type="message", duration=5,
        )

    # Populate filter dropdowns as soon as data is available
    @reactive.effect
    @reactive.event(all_data)
    def _update_filter_choices():
        df = all_data.get()
        if df.empty:
            return
        classes = sorted(df["Grad_Class"].dropna().unique().astype(int))
        years   = sorted(df["Exam_Year"].dropna().unique().astype(int))
        names   = sorted(df["Name"].dropna().unique())
        # Start with a blank prompt so the user consciously picks a class
        class_choices = {"": "— select a class —"}
        class_choices.update({str(c): f"Class of {c}" for c in classes})
        ui.update_select("dash_class",
                         choices=class_choices,
                         selected="")
        ui.update_select("dash_year",
                         choices={str(y): str(y) for y in years},
                         selected=str(years[-1]))
        ui.update_select("calc_resident",
                         choices={n: n for n in names},
                         selected=names[0] if names else None)

    # ── Upload tab ────────────────────────────────────────────────────────────
    @render.ui
    def upload_status():
        df = all_data.get()
        if df.empty:
            return ui.p("No files loaded yet.", style="color:#aaa; font-size:0.85em;")
        years = sorted(df["Exam_Year"].dropna().unique().astype(int))
        is_demo = _using_demo.get()
        pill_style = (
            "display:inline-flex; align-items:center; gap:6px;"
            "background:#fff3e0; color:#bf360c;"
            "padding:6px 14px; border-radius:20px; font-size:0.85em; font-weight:600; margin-top:8px;"
            if is_demo else ""
        )
        label = (
            f"Demo · {len(years)} year(s) · {df['ID'].nunique()} residents"
            if is_demo
            else f"✓ {len(years)} year(s) · {df['ID'].nunique()} residents"
        )
        return ui.div(
            ui.div(label, class_="" if is_demo else "status-pill",
                   style=pill_style if is_demo else ""),
            ui.p(", ".join(str(y) for y in years), style="font-size:0.8em; color:#666; margin-top:6px;"),
            *(
                [ui.p("Anonymized sample data — upload your own files to replace.",
                       style="font-size:0.75em; color:#999; margin-top:2px;")]
                if is_demo else []
            ),
        )

    @render.ui
    def upload_summary():
        df = all_data.get()
        if df.empty:
            return ui.div(
                # ── Banner ──────────────────────────────────────────────
                ui.div(
                    ui.h2("ITE Nomogram Dashboard", style="font-weight:700; margin-bottom:10px;"),
                    ui.p(
                        "A tool for Internal Medicine Residency Programs to use ACP In-Training "
                        "Exam (ITE) scores to estimate the likelihood of a resident passing the "
                        "ABIM Certifying Exam. Results are presented at both the program and "
                        "individual resident level.",
                        style="opacity:0.9; font-size:0.97em; max-width:680px; margin:0 auto 10px;",
                    ),
                    ui.p(
                        "No data is stored or transmitted — all processing occurs within your browser session.",
                        style="opacity:0.75; font-size:0.82em; margin:0;",
                    ),
                    class_="welcome-banner",
                ),
                # ── Disclaimer ─────────────────────────────────────────
                ui.div(
                    ui.HTML(
                        "<strong>Informational Use Only.</strong> &nbsp;Predictions are based on the "
                        "McDonald et al. 2020 regression model and are intended to support — not replace — "
                        "clinical program director judgment. Individual board exam outcomes depend on many "
                        "factors beyond ITE performance."
                    ),
                    style=(
                        "background:#f5f8ff; border-left:4px solid #2F5496; border-radius:6px;"
                        "padding:12px 16px; font-size:0.83em; color:#4a5568; margin-bottom:18px;"
                    ),
                ),
                # ── How to use ─────────────────────────────────────────
                ui.div(
                    ui.div(
                        ui.div("1", class_="step-num"),
                        ui.tags.h5("Upload Files"),
                        ui.p("Select one or more NBME roster .xlsx files — you can select all years at once. "
                             "Or try Load Demo Data to explore first."),
                        class_="step-card",
                    ),
                    ui.div(
                        ui.div("2", class_="step-num"),
                        ui.tags.h5("View Dashboard"),
                        ui.p("Browse program-level stats, nomogram plots, and risk breakdowns."),
                        class_="step-card",
                    ),
                    ui.div(
                        ui.div("3", class_="step-num"),
                        ui.tags.h5("Resident Calculator"),
                        ui.p("Select any resident to view their score trajectory and predicted pass probability."),
                        class_="step-card",
                    ),
                    style="display:flex; gap:14px; flex-wrap:wrap;",
                ),
            )

        # Summary after load
        summary_rows = []
        for yr in sorted(df["Exam_Year"].dropna().unique().astype(int)):
            yr_df = df[df["Exam_Year"] == yr]
            high     = (yr_df["Risk_Level"] == "High Risk").sum()
            intermed = (yr_df["Risk_Level"] == "Intermediate Risk").sum()
            low_r    = (yr_df["Risk_Level"] == "Low Risk").sum()
            summary_rows.append(
                f'<tr class="tr-low"><td>{yr}</td><td>{len(yr_df)}</td>'
                f'<td>{yr_df["Pct_Correct"].mean():.1f}%</td>'
                f'<td><span class="badge-risk badge-high">{high}</span></td>'
                f'<td><span class="badge-risk badge-intermed">{intermed}</span></td>'
                f'<td><span class="badge-risk badge-low">{low_r}</span></td></tr>'
            )

        demo_banner = []
        if _using_demo.get():
            demo_banner = [ui.div(
                ui.HTML(
                    "<strong>Demo Mode</strong> — This is anonymized sample data based on "
                    "real ITE score distributions. Upload your own .xlsx files using the "
                    "sidebar to replace it."
                ),
                style=(
                    "background:#fff8e1; border-left:4px solid #f9a825; padding:12px 16px;"
                    "border-radius:6px; font-size:0.85em; color:#5d4037; margin-bottom:14px;"
                ),
            )]

        return ui.div(
            *demo_banner,
            section(
                "📋  Data Summary",
                ui.HTML(
                    '<table class="ite-table" style="max-width:680px">'
                    '<thead><tr><th>Year</th><th>Residents</th><th>Avg %</th>'
                    '<th>High Risk</th><th>Intermediate</th><th>Low Risk</th></tr></thead>'
                    f'<tbody>{"".join(summary_rows)}</tbody></table>'
                ),
                ui.p("Navigate to Program Dashboard or Resident Calculator to explore.",
                     style="margin-top:12px; color:#888; font-size:0.85em;"),
            )
        )

    # ── Dashboard tab ─────────────────────────────────────────────────────────
    @reactive.Calc
    def dash_subset():
        df = all_data.get()
        if df.empty:
            return pd.DataFrame()
        if input.dash_view() == "class":
            class_val = input.dash_class()
            if not class_val or class_val == "":
                return pd.DataFrame()
            gc = int(class_val)
            class_df = df[df["Grad_Class"] == gc]
            if class_df.empty:
                return class_df
            # Show only each resident's most recent (highest PGY) exam
            idx = class_df.groupby("ID")["PGY"].idxmax()
            return class_df.loc[idx].reset_index(drop=True)
        year_val = input.dash_year()
        if not year_val or year_val == "":
            return pd.DataFrame()
        yr  = int(year_val)
        sub = df[df["Exam_Year"] == yr]
        if input.dash_pgy() != "all":
            sub = sub[sub["PGY"] == int(input.dash_pgy())]
        return sub

    def _dash_empty_state():
        if all_data.get().empty:
            return ui.div(
                ui.div(
                    ui.div("📁", style="font-size:3em; margin-bottom:12px;"),
                    ui.h4("No data loaded", style="color:#2F5496; font-weight:600;"),
                    ui.p("Upload ITE roster files on the Upload Data tab to get started.",
                         style="color:#888;"),
                    style="text-align:center; padding:80px 20px;",
                ),
                class_="section-card",
            )
        return None

    @render.ui
    def dash_kpis():
        empty = _dash_empty_state()
        if empty is not None:
            return empty
        sub = dash_subset()
        if sub.empty:
            if input.dash_view() == "class" and not input.dash_class():
                return ui.p("Select a graduating class from the sidebar.", style="color:#aaa;")
            return ui.p("No data for this selection.", style="color:#aaa;")
        n        = len(sub)
        avg_pct  = sub["Pct_Correct"].mean()
        probs    = sub["Pass_Probability"].dropna()
        exp_fail = (1 - probs).sum()
        sd       = math.sqrt((probs * (1 - probs)).sum())
        high     = (sub["Risk_Level"] == "High Risk").sum()
        intermed = (sub["Risk_Level"] == "Intermediate Risk").sum()
        low_r    = (sub["Risk_Level"] == "Low Risk").sum()

        def kpi(val, label, extra_class=""):
            return ui.div(
                ui.div(val,   class_="kpi-value"),
                ui.div(label, class_="kpi-label"),
                class_=f"kpi-card {extra_class}",
            )

        return ui.div(
            kpi(str(n),              "Residents"),
            kpi(f"{avg_pct:.0f}%",   "Avg % Correct"),
            kpi(f"{exp_fail:.1f} ±{sd:.1f}", "Expected Failures", "kpi-fail"),
            kpi(str(high),    "High Risk",     "kpi-high"),
            kpi(str(intermed),"Intermediate",  "kpi-intermed"),
            kpi(str(low_r),   "Low Risk",      "kpi-low"),
            class_="kpi-grid",
        )

    @render.ui
    def dash_nomogram():
        sub = dash_subset()
        if sub.empty:
            return ui.div()
        if input.dash_view() == "class":
            title = f"Class of {input.dash_class()} — Nomogram"
        else:
            pgy_lbl = f"PGY-{input.dash_pgy()}" if input.dash_pgy() != "all" else "All PGY"
            title = f"{input.dash_year()} ITE — {pgy_lbl}"
        return section("📈  Nomogram",
                        ui.HTML(make_nomogram_fig(sub, title).to_html(
                            full_html=False, include_plotlyjs="cdn")))

    @render.ui
    def dash_bar():
        sub = dash_subset()
        if sub.empty:
            return ui.div()
        return section("📊  Risk Distribution",
                        ui.HTML(make_risk_bar_fig(sub).to_html(
                            full_html=False, include_plotlyjs="cdn")))

    @render.ui
    def dash_table():
        sub = dash_subset()
        if sub.empty:
            return ui.div()
        display = sub[["Name","PGY","Exam_Year","Pct_Correct","Percentile_Rank",
                        "Pass_Probability","Risk_Level"]
                      ].sort_values("Pass_Probability", ascending=True).copy()
        display["Pass_Probability"] = display["Pass_Probability"].apply(lambda x: f"{x:.1%}")
        display.columns = ["Name","PGY","Year","% Correct","Percentile",
                           "Pass_Probability","Risk_Level"]
        return section(
            "👥  Resident Detail",
            ui.HTML(make_risk_table_html(
                display,
                ["Name","PGY","Year","% Correct","Percentile","Pass_Probability","Risk_Level"],
                ["Name","PGY","Year","% Correct","Percentile","Pass Prob","Risk"],
            )),
        )

    # ── Calculator tab ────────────────────────────────────────────────────────
    def _calc_empty_state():
        if all_data.get().empty:
            return ui.div(
                ui.div(
                    ui.div("🔍", style="font-size:3em; margin-bottom:12px;"),
                    ui.h4("No data loaded", style="color:#2F5496; font-weight:600;"),
                    ui.p("Upload ITE roster files on the Upload Data tab to get started.",
                         style="color:#888;"),
                    style="text-align:center; padding:80px 20px;",
                ),
                class_="section-card",
            )
        return None

    @reactive.Calc
    def calc_resident_data():
        df = all_data.get()
        if df.empty:
            return pd.DataFrame()
        name_val = input.calc_resident()
        if not name_val or name_val == "":
            # Fallback: show first resident while the select updates via browser round-trip
            names = sorted(df["Name"].dropna().unique())
            if not names:
                return pd.DataFrame()
            name_val = names[0]
        return df[df["Name"] == name_val].sort_values("PGY")

    @render.ui
    def calc_cards():
        empty = _calc_empty_state()
        if empty is not None:
            return empty
        rdf = calc_resident_data()
        if rdf.empty:
            return ui.p("No data for this resident.", style="color:#aaa;")
        name = rdf.iloc[0]["Name"]
        cards = []
        for _, row in rdf.sort_values("PGY").iterrows():
            prob  = row["Pass_Probability"]
            risk  = row["Risk_Level"]
            color = RISK_COLORS.get(risk, "#999")
            pgy   = int(row["PGY"])
            yr    = int(row["Exam_Year"])
            pct   = row["Pct_Correct"]
            pct_rank = row.get("Percentile_Rank", None)

            if risk == "High Risk":
                rc_cls = "rc-high"
            elif risk == "Intermediate Risk":
                rc_cls = "rc-intermed"
            else:
                rc_cls = "rc-low"

            pctile_el = []
            if pct_rank is not None and not pd.isna(pct_rank):
                pctile_el = [ui.div(
                    f"{int(pct_rank)}th percentile",
                    style="font-size:0.78em; color:#aaa; margin-top:2px;",
                )]

            cards.append(ui.div(
                # Header row: PGY · Year
                ui.div(
                    ui.span(f"PGY-{pgy}", style="font-weight:700;"),
                    ui.span(f"  ·  {yr} ITE", style="color:#999;"),
                    style="font-size:0.88em; color:#555; margin-bottom:10px;",
                ),
                # % Correct — the primary score metric
                ui.div(f"{pct:.0f}%", class_="rc-pct"),
                ui.div("% Correct", class_="rc-pct-label"),
                *pctile_el,
                ui.tags.hr(style="margin:12px 0; border-color:#eee;"),
                # Predicted pass rate
                ui.div(f"{prob:.1%}", class_="rc-prob", style=f"color:{color};"),
                ui.div("Predicted Pass Rate",
                       style="font-size:0.72em; color:#aaa; margin-top:1px;"),
                ui.div(risk, class_="rc-risk", style=f"color:{color}; margin-top:6px;"),
                class_=f"res-card {rc_cls}",
            ))

        return section(
            f"👤  {name}",
            ui.div(*cards, class_="res-card-grid"),
        )

    @render.ui
    def calc_plots():
        rdf = calc_resident_data()
        if rdf.empty:
            return ui.div()
        name    = rdf.iloc[0]["Name"]
        traj    = make_trajectory_fig(rdf)
        nom     = make_nomogram_fig(rdf, f"{name} — Position on Nomogram")
        return ui.div(
            section("📈  Score Trajectory",
                    ui.HTML(traj.to_html(full_html=False, include_plotlyjs="cdn"))),
            section("🎯  Nomogram Position",
                    ui.HTML(nom.to_html(full_html=False, include_plotlyjs="cdn"))),
        )

    @render.ui
    def calc_table():
        rdf = calc_resident_data()
        if rdf.empty:
            return ui.div()
        display = rdf[["Exam_Year","PGY","Pct_Correct","Percentile_Rank",
                        "Pass_Probability","Risk_Level"]].copy()
        display["Pass_Probability"] = display["Pass_Probability"].apply(lambda x: f"{x:.1%}")
        display.columns = ["Year","PGY","% Correct","Percentile","Pass_Probability","Risk_Level"]
        return section(
            "📋  Exam History",
            ui.HTML(make_risk_table_html(
                display,
                ["Year","PGY","% Correct","Percentile","Pass_Probability","Risk_Level"],
                ["Year","PGY","% Correct","Percentile","Pass Prob","Risk"],
            )),
        )


app = App(app_ui, server)
