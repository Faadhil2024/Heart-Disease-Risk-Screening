import joblib
import pandas as pd
import streamlit as st
from pathlib import Path

# --------------------------------------------------
# Configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Heart Disease Risk Screening",
    page_icon="🫀",
    layout="wide"
)

ROOT = Path(__file__).resolve().parent

THRESHOLD = 0.30
DATA_PATH = ROOT / "data/heart+disease/processed.cleveland.data"

COLS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs",
    "restecg", "thalach", "exang", "oldpeak", "slope",
    "ca", "thal", "num"
]

SEX = {"Female": 0, "Male": 1}

CP = {
    "Typical angina": 1,
    "Atypical angina": 2,
    "Non-anginal pain": 3,
    "Asymptomatic": 4
}

YESNO = {"No": 0, "Yes": 1}

ECG = {
    "Normal": 0,
    "ST-T wave abnormality": 1,
    "LV hypertrophy": 2
}

SLOPE = {
    "Upsloping": 1,
    "Flat": 2,
    "Downsloping": 3
}

THAL = {
    "Normal": 3,
    "Fixed defect": 6,
    "Reversible defect": 7
}

NAMES = {
    "age": "Age",
    "sex": "Sex",
    "cp": "Chest pain type",
    "trestbps": "Blood pressure",
    "chol": "Cholesterol",
    "fbs": "Blood sugar",
    "restecg": "Resting ECG",
    "thalach": "Peak heart rate",
    "exang": "Exercise angina",
    "oldpeak": "ST depression",
    "slope": "ST slope",
    "ca": "Major vessels",
    "thal": "Thallium scan"
}

DEFAULT = dict(
    age=55, sex="Male", cp="Atypical angina",
    trestbps=130, chol=240, fbs="No",
    restecg="Normal", thalach=150, exang="No",
    oldpeak=1.0, slope="Flat", ca=0, thal="Normal"
)

HIGH = dict(
    age=65, sex="Male", cp="Asymptomatic",
    trestbps=150, chol=260, fbs="Yes",
    restecg="ST-T wave abnormality",
    thalach=110, exang="Yes",
    oldpeak=2.5, slope="Flat", ca=3,
    thal="Reversible defect"
)

LOW = dict(
    age=40, sex="Female", cp="Non-anginal pain",
    trestbps=115, chol=190, fbs="No",
    restecg="Normal", thalach=175, exang="No",
    oldpeak=0.0, slope="Upsloping", ca=0,
    thal="Normal"
)

# --------------------------------------------------
# Styling
# --------------------------------------------------

st.markdown("""
<style>

:root {
    --ink: #182c3a;
    --muted: #526573;
    --line: #dce4e9;
    --surface: #ffffff;
    --background: #f5f7f9;
    --accent: #176b78;
    --risk: #aa493e;
    --lower: #497c8b;
    --soft: #eaf0f3;
    --font: "Segoe UI", Arial, sans-serif;
}

.stApp {
    background: var(--background);
    color: var(--ink);
    font-family: var(--font);
}

.block-container {
    max-width: 1200px;
    padding: 2.5rem 2rem 3rem;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stToolbar"] {
    color: var(--ink);
}

.stMarkdown p,
.stMarkdown li,
.stMarkdown h1,
.stMarkdown h2,
.stMarkdown h3,
[data-testid="stWidgetLabel"] p {
    font-family: var(--font);
    color: var(--ink);
}

[data-testid="stCaptionContainer"] p {
    color: var(--muted);
    font-size: 13px;
    line-height: 1.6;
}

/* Header */

.brand {
    display: flex;
    align-items: center;
    gap: 10px;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1.4px;
    color: var(--accent);
    text-transform: uppercase;
    margin-bottom: 14px;
}

.brand-icon {
    width: 34px;
    height: 34px;
    background: #e1f0f1;
    border-radius: 8px;
    display: grid;
    place-items: center;
}

.intro {
    padding-bottom: 22px;
    border-bottom: 1px solid var(--line);
    margin-bottom: 12px;
}

.intro .page-title {
    font-size: clamp(28px, 3vw, 40px);
    font-weight: 650;
    line-height: 1.15;
    letter-spacing: -1.5px;
    color: var(--ink);
    margin: 0 0 10px;
    padding: 0;
}

.intro .subtitle {
    font-size: 15px;
    line-height: 1.7;
    color: var(--muted);
    max-width: 700px;
    margin-bottom: 14px;
}

.demo-badge {
    display: inline-block;
    font-size: 11px;
    font-weight: 650;
    color: #80551d;
    background: #fcf7ee;
    border: 1px solid #e7d4b5;
    border-radius: 5px;
    padding: 5px 9px;
}

/* Input cards */

[data-testid="stVerticalBlockBorderWrapper"] {
    border-color: var(--line);
    border-radius: 12px;
    background: var(--surface);
}

.st-key-patient,
.st-key-resting,
.st-key-exercise {
    background: var(--surface);
    border-radius: 12px;
    padding: 4px;
}

.section-heading {
    display: flex;
    align-items: center;
    gap: 9px;
    color: var(--ink);
    font-size: 16px;
    font-weight: 650;
    margin-bottom: 5px;
}

.section-number {
    width: 27px;
    height: 27px;
    display: inline-grid;
    place-items: center;
    border-radius: 6px;
    background: #e7f3f4;
    color: var(--accent);
    font-size: 11px;
    font-weight: 700;
}

.section-description {
    color: var(--muted) !important;
    font-size: 12px;
    margin-bottom: 12px;
    line-height: 1.5;
}

/* Form controls */

[data-testid="stWidgetLabel"] p {
    font-size: 13px;
    font-weight: 550;
}

.stNumberInput input,
.stSelectbox [data-baseweb="select"] {
    font-size: 14px;
    font-family: var(--font);
    color: var(--ink);
}

[data-baseweb="input"],
[data-baseweb="select"] > div {
    background-color: #f5f7f9;
    border-color: var(--line);
    color: var(--ink);
    border-radius: 7px;
}

.stNumberInput input {
    background-color: #f5f7f9;
    color: var(--ink);
}

.stNumberInput button {
    background: #f5f7f9;
    color: var(--ink);
}

[data-baseweb="popover"],
[data-baseweb="menu"],
[role="listbox"] {
    background: white;
    color: var(--ink);
}

[role="option"] {
    color: var(--ink);
    background: white;
}

[role="option"]:hover,
[role="option"][aria-selected="true"] {
    background: #e7f3f4;
}

.stButton button {
    min-height: 42px;
    border-radius: 7px;
    border: 1px solid var(--line);
    background: white;
    color: var(--ink);
    font-size: 13px;
    font-weight: 600;
    transition: background .15s, border-color .15s;
}

.stButton button p {
    color: inherit;
    font-size: 13px;
}

.stButton button:hover {
    border-color: var(--accent);
    background: #f1f8f8;
    color: var(--accent);
}

/* Result card */

.column-heading {
    font-size: 19px;
    font-weight: 650;
    color: var(--ink);
    letter-spacing: -.4px;
}

.result {
    background: white;
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 24px;
    color: var(--ink);
}

.result-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
}

.eyebrow {
    color: var(--muted);
    font-size: 11px;
    font-weight: 650;
    letter-spacing: .7px;
    text-transform: uppercase;
}

.live {
    font-size: 11px;
    color: var(--accent);
    font-weight: 600;
}

.live::before {
    content: "";
    display: inline-block;
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--accent);
    margin-right: 5px;
}

.score {
    font-size: clamp(52px, 6vw, 80px);
    font-weight: 650;
    letter-spacing: -4px;
    line-height: 1;
    margin-top: 18px;
    font-variant-numeric: tabular-nums;
    color: var(--ink);
}

.score span {
    font-size: .43em;
    color: var(--muted);
    letter-spacing: -1px;
    margin-left: 4px;
}

.track {
    position: relative;
    height: 8px;
    background: var(--soft);
    border-radius: 6px;
    margin-top: 24px;
}

.fill {
    height: 100%;
    border-radius: inherit;
    background: var(--lower);
}

.fill.flag {
    background: var(--risk);
}

.tick {
    position: absolute;
    width: 2px;
    top: -5px;
    bottom: -5px;
    background: #526573;
}

.scale {
    position: relative;
    height: 20px;
    font-size: 11px;
    color: var(--muted);
    margin: 10px 0 14px;
}

.scale span {
    position: absolute;
    white-space: nowrap;
}

.pill {
    display: inline-block;
    border-radius: 5px;
    padding: 7px 10px;
    font-size: 12px;
    font-weight: 650;
}

.pill.flag {
    background: #f9eeeb;
    color: #923b30;
}

.pill.clear {
    background: #eaf1f4;
    color: #365e71;
}

.result .message,
.result .fine {
    color: var(--muted);
    font-size: 13px;
    line-height: 1.65;
    margin-top: 12px;
}

.rule {
    border: 0;
    border-top: 1px solid var(--line);
    margin: 22px 0 18px;
}

/* Feature contributions */

.factor-title {
    font-size: 15px;
    font-weight: 650;
    color: var(--ink);
    margin-bottom: 10px;
}

.driver {
    display: grid;
    grid-template-columns: minmax(95px, 1fr) 1.1fr 45px;
    gap: 10px;
    align-items: center;
    padding: 9px 0;
    font-size: 12px;
    color: var(--ink);
}

.driver-bar {
    position: relative;
    height: 7px;
    background: var(--soft);
    border-radius: 4px;
}

.driver-bar::before {
    content: "";
    position: absolute;
    left: 50%;
    top: -3px;
    bottom: -3px;
    width: 1px;
    background: #8b9ca7;
}

.driver-bar i {
    position: absolute;
    top: 0;
    bottom: 0;
    border-radius: 4px;
}

.driver-label {
    font-size: 11px;
    color: var(--muted);
    text-align: right;
}

/* Safety notice */

.safety {
    border-left: 3px solid #bb9052;
    border-radius: 0 6px 6px 0;
    background: #fcf7ef;
    color: #634b32;
    padding: 12px;
    font-size: 12px;
    line-height: 1.65;
    margin-top: 18px;
}

/* Expandable guide */

[data-testid="stExpander"] {
    background: white;
    border-radius: 8px;
    color: var(--ink);
}

[data-testid="stExpander"] summary {
    color: var(--ink);
}

[data-testid="stExpander"] p {
    font-size: 14px;
    line-height: 1.7;
    color: var(--ink);
}

[data-testid="stExpander"] details {
    border-color: var(--line);
}

@media (max-width: 720px) {

    .block-container {
        padding: 1.5rem 1rem 2rem;
    }

    .result {
        padding: 18px;
    }

    .intro .page-title {
        font-size: 28px;
    }

    .driver {
        gap: 6px;
    }

}

.block-container {
    max-width: none !important;
    width: 100%;
    padding: 2.2rem 2rem 2rem !important;
}

/* Typography */

.stMarkdown p,
.stMarkdown li {
    font-size: 15px;
    line-height: 1.65;
}

[data-testid="stCaptionContainer"] p,
.stCaption p {
    color: #526573 !important;
    font-size: 14px !important;
}

[data-testid="stWidgetLabel"] p {
    font-size: 14px !important;
    font-weight: 550;
}

.stNumberInput input,
.stSelectbox [data-baseweb="select"] {
    font-size: 15px;
}

/* Card spacing */

.st-key-patient,
.st-key-resting,
.st-key-exercise {
    padding: 12px;
}

.section-heading {
    font-size: 17px;
}

.section-description {
    font-size: 14px;
    margin-bottom: 6px;
}

.column-heading {
    font-size: 21px;
}

/* Result readability */

.result {
    padding: 24px;
}

.eyebrow {
    font-size: 12px;
}

.driver {
    font-size: 14px;
    grid-template-columns: 140px 1fr 55px;
    padding: 8px 0;
}

.driver-label {
    font-size: 12px;
}

.result .fine,
.result .message {
    font-size: 14px;
}

.safety {
    font-size: 13px;
}

/* Reduce excessive vertical spacing */

.stMarkdown hr {
    border-color: #dce4e9;
    margin: 20px 0;
}

[data-testid="stExpander"] summary {
    font-size: 15px;
    font-weight: 500;
}

/* Mobile */

@media (max-width: 720px) {
    .block-container {
        padding: 1.25rem 1rem !important;
    }

    .driver {
        grid-template-columns: 100px 1fr 45px;
        font-size: 12px;
        gap: 6px;
    }

    .result {
        padding: 18px;
    }
}

</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# Model and explanations
# --------------------------------------------------

@st.cache_resource
def load():
    model = joblib.load(ROOT / "model.joblib")
    mean_t = None

    try:
        bg = pd.read_csv(
            DATA_PATH,
            header=None,
            names=COLS,
            na_values="?"
        ).drop(columns="num")

        xb = model.named_steps["prep"].transform(bg)

        mean_t = (
            xb.toarray() if hasattr(xb, "toarray") else xb
        ).mean(axis=0)

    except Exception:
        # Prediction remains available if background data is missing.
        pass

    return model, mean_t


def drivers(model, mean_t, row):
    """Feature contributions to model log-odds."""

    if mean_t is None:
        return []

    prep = model.named_steps["prep"]
    clf = model.named_steps["model"]

    x = prep.transform(row)

    if hasattr(x, "toarray"):
        x = x.toarray()

    contributions = {}

    for name, contribution in zip(
        prep.get_feature_names_out(),
        clf.coef_[0] * (x[0] - mean_t)
    ):
        base = name.split("__", 1)[1]

        key = (
            base if name.startswith("num__")
            else base.rsplit("_", 1)[0]
        )

        contributions[key] = (
            contributions.get(key, 0.0)
            + float(contribution)
        )

    return sorted(
        contributions.items(),
        key=lambda item: -abs(item[1])
    )


def driver_rows(items):

    top = [
        (key, value)
        for key, value in items
        if abs(value) >= 0.05
    ][:6]

    if not top:
        return ""

    maximum = max(abs(value) for _, value in top)

    rows = []

    for key, value in top:

        width = abs(value) / maximum * 50
        left = 50 if value > 0 else 50 - width

        color = "#aa493e" if value > 0 else "#497c8b"
        direction = "Raises" if value > 0 else "Lowers"

        rows.append(
            f'<div class="driver">'
            f'<span>{NAMES.get(key, key)}</span>'
            f'<span class="driver-bar">'
            f'<i style="left:{left:.1f}%;'
            f'width:{width:.1f}%;'
            f'background:{color}"></i>'
            f'</span>'
            f'<span class="driver-label">{direction}</span>'
            f'</div>'
        )

    return "".join(rows)


def load_preset(preset):
    st.session_state.update(preset)


def section_heading(number, title, description):

    st.markdown(
        f'<div class="section-heading">'
        f'<span class="section-number">{number}</span>'
        f'{title}</div>'
        f'<p class="section-description">{description}</p>',
        unsafe_allow_html=True
    )


model, mean_t = load()

for key, value in DEFAULT.items():
    st.session_state.setdefault(key, value)

# --------------------------------------------------
# Header
# --------------------------------------------------

st.html("""
<div class="intro">

    <div class="brand">
        
        Cardiovascular Research / Machine Learning
    </div>

    <h1 class="page-title">Heart Disease Risk Screening</h1>

    <p class="subtitle">
        Explore how clinical measurements influence an explainable
        machine learning model, with real-time predictions and
        individual feature contributions.
    </p>

    <span class="demo-badge">
        Research prototype &middot; Not for clinical diagnosis
    </span>

</div>
""")

# --------------------------------------------------
# Clinical inputs
# --------------------------------------------------

left, right = st.columns([1.25, 1], gap="medium")

with left:

    st.markdown(
        '<div class="column-heading">Clinical inputs</div>',
        unsafe_allow_html=True
    )

    st.caption(
        "Select an example profile or adjust the measurements."
    )

    b1, b2, b3 = st.columns([1, 1, 0.65])

    b1.button(
        "High-risk example",
        on_click=load_preset,
        args=(HIGH,),
        use_container_width=True
    )

    b2.button(
        "Low-risk example",
        on_click=load_preset,
        args=(LOW,),
        use_container_width=True
    )

    b3.button(
        "Reset",
        on_click=load_preset,
        args=(DEFAULT,),
        use_container_width=True
    )

    with st.container(border=True, key="patient"):

        section_heading(
            "01",
            "Patient information",
            "Basic demographic characteristics"
        )

        c1, c2 = st.columns(2)

        c1.number_input("Age", 20, 90, key="age")
        c2.selectbox("Sex", list(SEX), key="sex")

    with st.container(border=True, key="resting"):

        section_heading(
            "02",
            "Resting measurements",
            "Symptoms, laboratory values and resting ECG"
        )

        c1, c2 = st.columns(2)

        c1.selectbox("Chest pain type", list(CP), key="cp")
        c2.selectbox("Resting ECG", list(ECG), key="restecg")

        c1.number_input(
            "Resting blood pressure (mmHg)",
            80, 220,
            key="trestbps"
        )

        c2.number_input(
            "Cholesterol (mg/dL)",
            100, 600,
            key="chol"
        )

        c1.selectbox(
            "Fasting blood sugar > 120 mg/dL",
            list(YESNO),
            key="fbs"
        )

    with st.container(border=True, key="exercise"):

        section_heading(
            "03",
            "Exercise and imaging",
            "Exercise stress testing and imaging results"
        )

        c1, c2 = st.columns(2)

        c1.number_input(
            "Maximum heart rate achieved",
            60, 220,
            key="thalach"
        )

        c2.selectbox(
            "Exercise-induced angina",
            list(YESNO),
            key="exang"
        )

        c1.number_input(
            "ST depression (oldpeak)",
            0.0, 7.0,
            step=0.1,
            key="oldpeak"
        )

        c2.selectbox(
            "ST slope",
            list(SLOPE),
            key="slope"
        )

        c1.selectbox(
            "Major vessels (fluoroscopy)",
            [0, 1, 2, 3],
            key="ca"
        )

        c2.selectbox(
            "Thallium stress test",
            list(THAL),
            key="thal"
        )

# --------------------------------------------------
# Prediction
# --------------------------------------------------

s = st.session_state

row = pd.DataFrame([{
    "age": s.age,
    "trestbps": s.trestbps,
    "chol": s.chol,
    "thalach": s.thalach,
    "oldpeak": s.oldpeak,
    "ca": s.ca,
    "sex": SEX[s.sex],
    "cp": CP[s.cp],
    "fbs": YESNO[s.fbs],
    "restecg": ECG[s.restecg],
    "exang": YESNO[s.exang],
    "slope": SLOPE[s.slope],
    "thal": THAL[s.thal]
}]).astype(float)

prob = float(model.predict_proba(row)[0, 1])

pct = prob * 100
flagged = prob >= THRESHOLD

cls = "flag" if flagged else "clear"

threshold_pct = THRESHOLD * 100

status = (
    "Above screening threshold"
    if flagged else
    "Below screening threshold"
)

message = (
    "This prediction exceeds the model's experimental "
    "classification threshold."
    if flagged else
    "This prediction falls below the experimental threshold. "
    "It does not rule out heart disease."
)

contributions = driver_rows(
    drivers(model, mean_t, row)
)

contribution_html = ""

if contributions:
    contribution_html = (
        '<hr class="rule">'
        '<div class="factor-title">Prediction contributors</div>'
        + contributions +
        '<p class="fine">'
        'Contributions are relative to the average training profile. '
        'They describe model behaviour, not clinical importance '
        'or causation.'
        '</p>'
    )

# --------------------------------------------------
# Results
# --------------------------------------------------

with right:

    st.markdown(
        '<div class="column-heading">Model results</div>',
        unsafe_allow_html=True
    )

    st.caption("Logistic regression / UCI Cleveland dataset")

    st.markdown(
        f'<div class="result">'

        f'<div class="result-header">'
        f'<span class="eyebrow">Model-estimated probability</span>'
        f'<span class="live">Live prediction</span>'
        f'</div>'

        f'<div class="score">{pct:.1f}<span>%</span></div>'

        f'<div class="track">'
        f'<div class="fill {cls}" '
        f'style="width:{pct:.2f}%"></div>'
        f'<div class="tick" '
        f'style="left:{threshold_pct}%"></div>'
        f'</div>'

        f'<div class="scale">'
        f'<span style="left:0">0%</span>'
        f'<span style="left:{threshold_pct}%;'
        f'transform:translateX(-50%)">'
        f'Threshold {threshold_pct:.0f}%</span>'
        f'<span style="right:0">100%</span>'
        f'</div>'

        f'<span class="pill {cls}">{status}</span>'
        f'<p class="message">{message}</p>'

        f'{contribution_html}'

        f'<p class="fine">'
        f'The percentage is a model output for dataset disease status, '
        f'not a validated estimate of personal or future-event risk.'
        f'</p>'

        f'<div class="safety">'
        f'<strong>Important:</strong> Do not use this tool to delay care. '
        f'If experiencing possible heart attack symptoms, such as '
        f'chest discomfort or shortness of breath, contact local '
        f'emergency services.'
        f'</div>'

        f'</div>',
        unsafe_allow_html=True
    )

    notes = []

    if s.chol > 400:
        notes.append(
            "This cholesterol value is rare in the training data."
        )

    if s.trestbps > 190 or s.trestbps < 90:
        notes.append(
            "This blood pressure value is outside the range "
            "represented by most training samples."
        )

    if s.age < 30:
        notes.append(
            "Very few training samples represent patients under 30."
        )

    for note in notes:
        st.warning(note)

# --------------------------------------------------
# Clinical terminology
# --------------------------------------------------

st.divider()

st.subheader("Understanding the clinical terms")

st.caption(
    "A reference for the dataset's input fields, "
    "not an interpretation of individual test results."
)

with st.expander("Chest pain type"):

    st.markdown("""
    - **Typical angina:** Chest discomfort fitting the typical
      pattern of angina.
    - **Atypical angina:** Discomfort that does not fit all
      the typical characteristics.
    - **Non-anginal pain:** Pain classified as non-anginal
      during clinical assessment.
    - **Asymptomatic:** No reported symptoms in the recorded
      chest pain classification.

    These categories should come from a clinical assessment,
    not a self-diagnosis.
    """)

with st.expander("Resting ECG"):

    st.markdown("""
    An electrocardiogram records the electrical activity of
    the heart.

    - **Normal:** Recorded as normal in the dataset.
    - **ST-T wave abnormality:** An abnormal ST segment or T wave.
    - **LV hypertrophy:** A finding associated with thickening
      of the left ventricular muscle.
    """)

with st.expander("Exercise-induced angina"):

    st.markdown("""
    Whether angina was recorded during the exercise test.
    Select the value documented in the test results.
    """)

with st.expander("ST depression and ST slope"):

    st.markdown("""
    **ST depression (oldpeak)** records the depression of the
    ST segment during exercise relative to rest.

    **ST slope** describes the shape of the segment:

    - Upsloping
    - Flat
    - Downsloping

    Interpretation depends on the complete exercise test
    and clinical context.
    """)

with st.expander("Major vessels (fluoroscopy)"):

    st.markdown("""
    The number of major vessels visualised using fluoroscopy,
    as recorded in the UCI dataset.

    Values range from 0 to 3. This field should not be
    interpreted as a direct count of blocked arteries.
    """)

with st.expander("Thallium stress test"):

    st.markdown("""
    A nuclear imaging test used to assess blood supply to
    the heart muscle.

    The dataset records three categories:

    - Normal
    - Fixed defect
    - Reversible defect

    Use the classification recorded in the imaging report.
    """)

with st.expander("Other clinical measurements"):

    st.markdown("""
    - **Resting blood pressure:** Recorded in mmHg.
    - **Cholesterol:** Recorded in mg/dL.
    - **Fasting blood sugar:** Whether the recorded value
      exceeds 120 mg/dL.
    - **Maximum heart rate:** The maximum recorded heart rate
      during the exercise test.

    All values should come from recorded measurements.
    """)

# --------------------------------------------------
# Model information
# --------------------------------------------------

st.divider()

st.subheader("Behind the model")

st.caption(
    "Why logistic regression was selected and how the model "
    "was evaluated during development."
)

with st.expander("Model comparison"):

    st.markdown(
        "Results from repeated five-fold cross-validation "
        "on the Cleveland dataset."
    )

    comparison = pd.DataFrame({
        "Model": [
            "Logistic Regression",
            "Random Forest",
            "XGBoost"
        ],
        "Recall": [0.781, 0.776, 0.773],
        "Precision": [0.856, 0.835, 0.820],
        "ROC-AUC": [0.913, 0.907, 0.888]
    })

    st.dataframe(
        comparison,
        hide_index=True,
        use_container_width=True
    )

    st.markdown(
        "**Why logistic regression?** It achieved marginally "
        "better results while remaining simpler and easier "
        "to explain."
    )

with st.expander("Why a 30% classification threshold?"):

    threshold_results = pd.DataFrame({
        "Threshold": ["50%", "40%", "30%", "25%", "20%"],
        "Missed positive cases": [29, 23, 17, 13, 10],
        "False positives": [17, 27, 44, 53, 59],
        "Recall": [0.79, 0.83, 0.88, 0.91, 0.93],
        "Precision": [0.87, 0.81, 0.74, 0.70, 0.69]
    })

    st.dataframe(
        threshold_results,
        hide_index=True,
        use_container_width=True
    )

    st.markdown("""
    The 30% threshold was selected to reduce missed
    positive cases while balancing false positives.

    The threshold was selected and evaluated using the
    same out-of-fold predictions, so its performance
    estimate may be optimistic. It is not a clinically
    validated decision threshold.
    """)

with st.expander("Cross-hospital generalisation"):

    site_results = pd.DataFrame({
        "Dataset": ["Hungarian", "Switzerland", "VA Long Beach"],
        "ROC-AUC": [0.878, 0.752, 0.738],
        "Recall at 30%": [0.87, 0.89, 0.91],
        "False positives": ["62/188", "6/8", "35/51"]
    })

    st.dataframe(
        site_results,
        hide_index=True,
        use_container_width=True
    )

    st.markdown("""
    Performance varies across hospitals.

    The cross-hospital experiment used a separate
    10-feature model because three features were largely
    unavailable outside Cleveland.

    These results therefore do not represent external
    validation of the exact 13-feature model used in
    this application.

    Switzerland also contained only eight negative cases,
    limiting the reliability of its evaluation metrics.
    """)

with st.expander("Model limitations"):

    st.markdown("""
    - Small historical training dataset.
    - Restricted representation of different populations.
    - Experimental rather than clinically validated threshold.
    - Performance varies across hospitals.
    - Requires recorded clinical measurements.
    - Not suitable for self-diagnosis.
    - Individual model contributions do not establish causation.
    """)

# --------------------------------------------------
# Footer
# --------------------------------------------------

st.divider()

st.caption(
    "Heart Disease Risk Screening | "
    "Faadhil Mohiadeen | "
    "Computer Science (Intelligent Computing), USM"
)

st.caption(
    "Python · scikit-learn · Logistic Regression · Streamlit"
)

st.caption(
    "Dataset: [UCI Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease)"
    " | [GitHub Repository]"
    "(https://github.com/Faadhil2024/Heart-Disease-Risk-Screening)"
)

st.caption("Educational research prototype. Not medical advice.")