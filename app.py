Python
App
 · PY
import joblib
import pandas as pd
import streamlit as st
 
st.set_page_config(page_title="Does this field need water?", page_icon="💧", layout="wide")
 
# ------------------------------------------------------------------
# Style: the page is a cross-section of a field. Inputs are stacked like
# soil layers (sky, crop, soil, water supply) and the result is a water tank.
# ------------------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,800&family=Instrument+Sans:wght@400;500;600&display=swap');
 
:root {
  --chalk: #F1F5F1;
  --ink: #10302F;
  --muted: #5B706C;
  --water: #1D6FA5;
  --water-deep: #0E4A73;
  --sun: #D9791A;
  --line: #C6D2C9;
}
 
html, body, .stApp, [data-testid="stAppViewContainer"] {
  background: var(--chalk) !important;
  font-family: 'Instrument Sans', sans-serif;
  color: var(--ink);
}
[data-testid="stHeader"] { background: transparent; }
#MainMenu, footer { visibility: hidden; }
.block-container { max-width: 1180px; padding-top: 2.2rem; padding-bottom: 4rem; }
 
h1.hero {
  font-family: 'Bricolage Grotesque', sans-serif;
  font-weight: 800;
  font-size: clamp(2.3rem, 5.2vw, 3.9rem);
  line-height: 1.02;
  letter-spacing: -0.025em;
  margin: 0 0 .7rem 0;
  color: var(--ink);
  max-width: 14ch;
}
p.lede { max-width: 56ch; font-size: 1.08rem; line-height: 1.55; color: var(--muted); margin: 0 0 2rem 0; }
 
/* ---------- layers ---------- */
.layer-head { display: flex; align-items: baseline; gap: .8rem; margin: 0 0 .9rem 0; }
.layer-head h3 {
  font-family: 'Bricolage Grotesque', sans-serif; font-weight: 800; font-size: 1.45rem;
  margin: 0; letter-spacing: -0.01em; color: var(--ink);
}
.layer-head span { color: var(--muted); font-size: .92rem; }
 
[class*="st-key-layer_"] { padding: 1.4rem 1.6rem 1.1rem 1.6rem; border-left: 8px solid; border-radius: 2px; margin-bottom: 3px; }
.st-key-layer_sky   { background: #DDEBF3; border-color: #7DB6D6; }
.st-key-layer_crop  { background: #E1EDD8; border-color: #5E9A4A; }
.st-key-layer_soil  { background: #EBDFCF; border-color: #7A5233; }
.st-key-layer_water { background: #D3E4EF; border-color: var(--water); }
 
label p, [data-testid="stWidgetLabel"] p { font-weight: 600 !important; font-size: .9rem !important; color: var(--ink) !important; }
[data-baseweb="select"] > div { background: rgba(255,255,255,.75) !important; border-radius: 3px !important; border-color: rgba(16,48,47,.25) !important; }
[data-testid="stSlider"] [data-testid="stTickBarMin"], [data-testid="stSlider"] [data-testid="stTickBarMax"] { color: var(--muted); }
 
/* ---------- result panel ---------- */
.st-key-panel { position: sticky; top: 1.2rem; }
.st-key-go button {
  width: 100%; background: var(--ink); color: #fff; border: 0; border-radius: 3px;
  padding: .85rem 1rem; font-weight: 600; font-size: 1.02rem; font-family: 'Instrument Sans', sans-serif;
}
.st-key-go button:hover { background: var(--water-deep); color: #fff; border: 0; }
.st-key-go button:focus-visible { outline: 3px solid var(--water); outline-offset: 2px; }
 
.gauge { display: flex; gap: 1.2rem; align-items: stretch; margin-top: 1.2rem; }
.gauge svg { flex: 0 0 auto; }
.gauge .read { display: flex; flex-direction: column; justify-content: center; }
.verdict { font-family: 'Bricolage Grotesque', sans-serif; font-weight: 800; font-size: 2.5rem; line-height: 1; letter-spacing: -0.02em; margin: 0 0 .5rem 0; }
.advice { font-size: 1.02rem; line-height: 1.5; color: var(--ink); max-width: 24ch; margin: 0; }
.hint { font-size: .86rem; color: var(--muted); margin-top: .9rem; }
.stale { opacity: .4; transition: opacity .2s; }
 
.zone { font-family: 'Instrument Sans', sans-serif; font-size: 13px; fill: var(--muted); }
.zone.on { fill: var(--ink); font-weight: 600; }
.water-g { transform: translateY(var(--y)); animation: rise 1.1s cubic-bezier(.2,.8,.2,1) both; }
@keyframes rise { from { transform: translateY(345px); } to { transform: translateY(var(--y)); } }
@media (prefers-reduced-motion: reduce) { .water-g { animation: none; } }
</style>
""",
    unsafe_allow_html=True,
)
 
LABELS = {0: "Low", 1: "Medium", 2: "High"}
VERDICT = {
    0: ("Low need", "No irrigation is needed right now.", "#1D6FA5"),
    1: ("Medium need", "Plan a moderate irrigation soon.", "#0E4A73"),
    2: ("High need", "Irrigate this field as soon as possible.", "#D9791A"),
}
# Water level of the tank (fraction of its height) for each class.
LEVEL = {0: 0.17, 1: 0.50, 2: 0.84}
 
 
@st.cache_resource
def load_artifacts():
    return joblib.load("irrigation_model.pkl")
 
 
art = load_artifacts()
model = art["model"]
scaler = art["scaler"]
train_columns = art["train_columns"]
feature_order = art["feature_order"]
cat_features = art["cat_features"]
cat_choices = art["cat_choices"]
num_stats = art["num_stats"]
 
NAMES = {
    "Soil_Type": "Soil type",
    "Soil_pH": "Soil pH",
    "Soil_Moisture": "Soil moisture (%)",
    "Organic_Carbon": "Organic carbon",
    "Electrical_Conductivity": "Electrical conductivity",
    "Temperature_C": "Temperature (°C)",
    "Humidity": "Humidity (%)",
    "Rainfall_mm": "Rainfall (mm)",
    "Sunlight_Hours": "Sunlight (hours)",
    "Wind_Speed_kmh": "Wind speed (km/h)",
    "Crop_Type": "Crop",
    "Crop_Growth_Stage": "Growth stage",
    "Season": "Season",
    "Irrigation_Type": "Irrigation type",
    "Water_Source": "Water source",
    "Field_Area_hectare": "Field area (hectares)",
    "Mulching_Used": "Mulching used",
    "Previous_Irrigation_mm": "Previous irrigation (mm)",
    "Region": "Region",
}
STEP = {
    "Soil_pH": 0.1, "Soil_Moisture": 0.1, "Organic_Carbon": 0.01, "Electrical_Conductivity": 0.01,
    "Temperature_C": 0.1, "Humidity": 0.1, "Rainfall_mm": 1.0, "Sunlight_Hours": 0.1,
    "Wind_Speed_kmh": 0.1, "Field_Area_hectare": 0.1, "Previous_Irrigation_mm": 1.0,
}
LAYERS = [
    ("sky", "The sky", "Weather and place",
     ["Season", "Region", "Temperature_C", "Humidity", "Rainfall_mm", "Sunlight_Hours", "Wind_Speed_kmh"]),
    ("crop", "The crop", "What is growing, and where it is in its cycle",
     ["Crop_Type", "Crop_Growth_Stage", "Field_Area_hectare"]),
    ("soil", "The soil", "What the roots are standing in",
     ["Soil_Type", "Soil_pH", "Soil_Moisture", "Organic_Carbon", "Electrical_Conductivity"]),
    ("water", "The water supply", "How water reaches the field",
     ["Irrigation_Type", "Water_Source", "Mulching_Used", "Previous_Irrigation_mm"]),
]
 
 
def field_input(feature):
    label = NAMES[feature]
    if feature in cat_features:
        return st.selectbox(label, cat_choices[feature], key=feature)
    s = num_stats[feature]
    step = STEP[feature]
    return st.slider(
        label,
        min_value=float(s["min"]),
        max_value=float(s["max"]),
        value=float(round(s["median"], 2)),
        step=step,
        key=feature,
    )
 
 
def tank(pred=None):
    """SVG water tank. pred=None draws it empty."""
    H, top = 340, 12
    water = ""
    if pred is not None:
        y = top + H * (1 - LEVEL[pred])
        color = VERDICT[pred][2]
        wave = "M0 0 Q 17 -9 35 0 T 70 0 T 105 0 T 140 0 V 400 H 0 Z"
        water = (
            f'<g clip-path="url(#tank)"><g class="water-g" style="--y:{y - top:.0f}px">'
            f'<g transform="translate(20,{top})"><path d="{wave}" fill="{color}" opacity=".92"/></g></g></g>'
        )
    zones = ""
    for i, name in enumerate(["High", "Medium", "Low"]):
        cls = "zone on" if pred is not None and LABELS[pred] == name else "zone"
        zones += f'<text class="{cls}" x="140" y="{top + H / 6 + i * H / 3 + 4}">{name}</text>'
    ticks = "".join(
        f'<line x1="20" x2="{x2}" y1="{top + H * f}" y2="{top + H * f}" stroke="#10302F" stroke-width="1.5" stroke-dasharray="4 4" opacity=".45"/>'
        for f, x2 in ((1 / 3, 128), (2 / 3, 128))
    )
    return f"""
<svg width="205" height="{H + 2 * top}" viewBox="0 0 205 {H + 2 * top}" role="img"
     aria-label="Irrigation need gauge">
  <defs><clipPath id="tank"><rect x="22" y="{top + 1}" width="96" height="{H - 2}" rx="14"/></clipPath></defs>
  <rect x="20" y="{top}" width="100" height="{H}" rx="16" fill="#fff" stroke="#10302F" stroke-width="3"/>
  {water}
  {ticks}
  <rect x="20" y="{top}" width="100" height="{H}" rx="16" fill="none" stroke="#10302F" stroke-width="3"/>
  {zones}
</svg>"""
 
 
# ------------------------------------------------------------------
# Page
# ------------------------------------------------------------------
st.markdown('<h1 class="hero">Does this field need water today?</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="lede">Describe the field from the sky down to the water supply. '
    "The model rates its irrigation need as low, medium or high.</p>",
    unsafe_allow_html=True,
)
 
left, right = st.columns([1.55, 1], gap="large")
 
values = {}
with left:
    for key, title, sub, feats in LAYERS:
        with st.container(key=f"layer_{key}"):
            st.markdown(
                f'<div class="layer-head"><h3>{title}</h3><span>{sub}</span></div>',
                unsafe_allow_html=True,
            )
            cols = st.columns(2)
            for i, f in enumerate(feats):
                with cols[i % 2]:
                    values[f] = field_input(f)
 
with right:
    with st.container(key="panel"):
        with st.container(key="go"):
            clicked = st.button("Check irrigation need", use_container_width=True)
 
        if clicked:
            row = pd.DataFrame([values], columns=feature_order)
            # drop_first=False is important: the app encodes a single row,
            # so drop_first=True would remove the only category present.
            # reindex() then keeps exactly the columns used in training.
            encoded = pd.get_dummies(row, columns=cat_features, drop_first=False)
            encoded = encoded.reindex(columns=train_columns, fill_value=0).astype(float)
            scaled = scaler.transform(encoded)
            st.session_state["pred"] = int(model.predict(scaled)[0])
            st.session_state["checked_values"] = dict(values)
 
        pred = st.session_state.get("pred")
        if pred is None:
            st.markdown(
                f'<div class="gauge">{tank(None)}<div class="read">'
                '<p class="advice">Set the four layers, then press the button to fill the tank.</p></div></div>',
                unsafe_allow_html=True,
            )
        else:
            stale = st.session_state.get("checked_values") != values
            title, advice, color = VERDICT[pred]
            hint = '<p class="hint">Inputs changed. Check again to update.</p>' if stale else ""
            st.markdown(
                f'<div class="gauge {"stale" if stale else ""}">{tank(pred)}<div class="read">'
                f'<p class="verdict" style="color:{color}">{title}</p>'
                f'<p class="advice">{advice}</p></div></div>{hint}',
                unsafe_allow_html=True,
            )
