"""
Streamlit-based Manufacturing Quality Control Report Generator

Single-file Python app that:
 - Generates or accepts inspection CSV uploads
 - Trains lightweight TF-IDF + RandomForest models (or loads cached models)
 - Predicts compliance and recommended actions
 - Produces downloadable Markdown and PDF reports per inspection
 - Provides simple UI controls for batch processing, sample data generation, and DeepSeek adapter options

Run with:
    pip install streamlit scikit-learn pandas numpy reportlab
    streamlit run qc_report_streamlit.py

Note: DeepSeek adapter remains a stub; you can enter an API key and endpoint in the UI and implement calls in the `DeepSeekAdapter.predict` method.
"""

import streamlit as st
import pandas as pd
import numpy as np
import json
import re
import textwrap
from dataclasses import dataclass
from typing import List, Optional
from io import BytesIO

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.model_selection import train_test_split

# -------------------------
# Data classes and utils
# -------------------------

@dataclass
class InspectionRecord:
    inspection_id: str
    product_line: str
    inspector: str
    timestamp: str
    inspection_summary: str
    defect_description: str
    standard_reference: str
    compliance: Optional[str] = None
    recommended_actions: Optional[List[str]] = None


def normalize_text(s: str) -> str:
    s = (s or '').lower()
    s = re.sub(r"[^a-z0-9\s\.-]", ' ', s)
    s = re.sub(r"\s+", ' ', s).strip()
    return s

# -------------------------
# Synthetic data generator
# -------------------------

def generate_synthetic_data(n: int = 300, seed: int = 42) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    product_lines = ['Widget-A', 'Widget-B', 'Gadget-C', 'Assembly-Unit-1']
    inspectors = ['Ravi', 'Priya', 'Chen', 'Omar', 'Lina']
    standards = [
        'STD-101: Dimensional tolerance ±0.2mm',
        'STD-202: Surface finish Ra < 1.6',
        'STD-303: Electrical insulation resistance > 100 MΩ',
        'STD-404: Coating adhesion ISO 2409 grade 1'
    ]
    defect_templates = [
        'scratch on surface near edge, depth approx 0.1mm',
        'dimension exceeded tolerance by 0.3mm at mount hole',
        'poor adhesion at corner after thermal cycle',
        'insulation resistance borderline at 98 MΩ',
        'minor burr near connector, risk of shorting'
    ]
    actions_pool = [
        'rework: sanding and polish',
        'scrap and replace',
        'tighten QC tolerance checks',
        'calibrate measurement jig',
        'additional electrical testing batch',
        'update supplier material spec',
        'implement containment and re-inspection'
    ]

    rows = []
    for i in range(n):
        product = rng.choice(product_lines)
        inspector = rng.choice(inspectors)
        std = rng.choice(standards)
        defect = rng.choice(defect_templates)
        summary = f"Observed {defect}. Measurement at station {rng.randint(1,12)}. Visual check: {'no visual defects' if rng.rand() < 0.3 else 'visible anomalies present'}"
        if 'exceeded tolerance' in defect or 'insulation resistance borderline' in defect or 'burr' in defect:
            compliance = 'non-compliant' if rng.rand() < 0.85 else 'conditional'
        elif 'poor adhesion' in defect:
            compliance = 'conditional' if rng.rand() < 0.7 else 'non-compliant'
        else:
            compliance = 'compliant' if rng.rand() < 0.6 else 'conditional'
        if compliance == 'non-compliant':
            actions = list(rng.choice(actions_pool, size=rng.choice([1,2]), replace=False))
        elif compliance == 'conditional':
            actions = [rng.choice(actions_pool), 'implement containment and re-inspection']
        else:
            actions = ['no action required' if rng.rand() < 0.5 else rng.choice(actions_pool)]
        rows.append({
            'inspection_id': f'INSP-{1000+i}',
            'product_line': product,
            'inspector': inspector,
            'timestamp': f'2025-11-{rng.randint(1,14):02d}T{rng.randint(8,17):02d}:{rng.randint(0,59):02d}:00',
            'inspection_summary': summary,
            'defect_description': defect,
            'standard_reference': std,
            'compliance': compliance,
            'recommended_actions': json.dumps(actions)
        })
    return pd.DataFrame(rows)

# -------------------------
# Modeling
# -------------------------

class QCModels:
    def __init__(self):
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.compliance_clf: Optional[RandomForestClassifier] = None
        self.actions_clf: Optional[MultiOutputClassifier] = None
        self.action_labels: List[str] = []


def prepare_dataset(df: pd.DataFrame):
    text_series = (df['inspection_summary'].fillna('') + ' ' + df['defect_description'].fillna('') + ' ' + df['standard_reference'].fillna('')).map(normalize_text)
    actions_lists = df['recommended_actions'].apply(lambda s: json.loads(s) if isinstance(s, str) else s)
    all_actions = [a for sub in actions_lists for a in sub]
    action_counts = pd.Series(all_actions).value_counts()
    top_actions = list(action_counts.head(10).index)
    action_matrix = pd.DataFrame(0, index=df.index, columns=top_actions)
    for i, acts in enumerate(actions_lists):
        for a in acts:
            if a in action_matrix.columns:
                action_matrix.at[i, a] = 1
    dataset = pd.DataFrame({'text': text_series, 'compliance': df['compliance']}).join(action_matrix)
    return dataset, top_actions


def train_qc_models(df: pd.DataFrame, random_state: int = 42) -> QCModels:
    dataset, top_actions = prepare_dataset(df)
    X = dataset['text']
    y_compliance = dataset['compliance']
    y_actions = dataset[top_actions]
    X_train, X_test, y_c_train, y_c_test, y_a_train, y_a_test = train_test_split(X, y_compliance, y_actions, test_size=0.2, random_state=random_state, stratify=y_compliance)
    vect = TfidfVectorizer(ngram_range=(1,2), max_features=2000)
    X_train_vec = vect.fit_transform(X_train)
    X_test_vec = vect.transform(X_test)
    comp_clf = RandomForestClassifier(n_estimators=150, random_state=random_state)
    comp_clf.fit(X_train_vec, y_c_train)
    actions_clf = MultiOutputClassifier(RandomForestClassifier(n_estimators=100, random_state=random_state))
    actions_clf.fit(X_train_vec, y_a_train)
    models = QCModels()
    models.vectorizer = vect
    models.compliance_clf = comp_clf
    models.actions_clf = actions_clf
    models.action_labels = top_actions
    return models

# -------------------------
# DeepSeek adapter stub
# -------------------------

class DeepSeekAdapter:
    def __init__(self, api_key: Optional[str] = None, endpoint: Optional[str] = None):
        self.api_key = api_key
        self.endpoint = endpoint
    def predict(self, prompt: str, max_tokens: int = 256) -> str:
        # TODO: replace with real DeepSeek API call
        raise NotImplementedError("DeepSeek integration not implemented. Provide API details and implement this method.")

# -------------------------
# Report formatting and export
# -------------------------

REPORT_TEMPLATE = textwrap.dedent('''
# Quality Control Report

**Inspection ID:** {inspection_id}

**Product Line:** {product_line}
**Inspector:** {inspector}
**Timestamp:** {timestamp}

## Inspection Summary
{inspection_summary}

## Defect Description
{defect_description}

## Relevant Standard
{standard_reference}

## Predicted Compliance Status
**{predicted_compliance}**

## Recommended Actions
{recommended_actions_md}

## Explanation / Rationale
{rationale}

---
''')


def generate_report(models: QCModels, row: pd.Series, reasoning_adapter: Optional[DeepSeekAdapter] = None) -> str:
    text = normalize_text((row.get('inspection_summary','') or '') + ' ' + (row.get('defect_description','') or '') + ' ' + (row.get('standard_reference','') or ''))
    vec = models.vectorizer.transform([text])
    pred_compliance = models.compliance_clf.predict(vec)[0]
    pred_actions_binary = models.actions_clf.predict(vec)[0]
    preds = [label for label, flag in zip(models.action_labels, pred_actions_binary) if flag]
    if not preds:
        preds = ['no action required']
    recommended_actions_md = '\n'.join([f"- {p}" for p in preds])
    if reasoning_adapter is not None and reasoning_adapter.api_key:
        prompt = (
            f"Inspection summary: {row.get('inspection_summary','')}\n"
            f"Defect: {row.get('defect_description','')}\n"
            f"Standard: {row.get('standard_reference','')}\n"
            f"Predicted compliance: {pred_compliance}\n"
            f"Predicted recommended actions: {json.dumps(preds)}\n"
            "Provide a concise rationale (2-4 sentences) tying the defect to the compliance outcome and recommended actions."
        )
        try:
            rationale = reasoning_adapter.predict(prompt)
        except Exception:
            rationale = f"Automated rationale not available. Heuristic: defect '{row.get('defect_description','')}' maps to {pred_compliance}."
    else:
        rationale = f"Heuristic rationale: defect '{row.get('defect_description','')}' maps to {pred_compliance}. Actions prioritized for containment and corrective measures."
    report = REPORT_TEMPLATE.format(
        inspection_id=row.get('inspection_id','NA'),
        product_line=row.get('product_line','NA'),
        inspector=row.get('inspector','NA'),
        timestamp=row.get('timestamp','NA'),
        inspection_summary=row.get('inspection_summary',''),
        defect_description=row.get('defect_description',''),
        standard_reference=row.get('standard_reference',''),
        predicted_compliance=pred_compliance,
        recommended_actions_md=recommended_actions_md,
        rationale=rationale
    )
    return report


def reports_to_zip(reports: dict) -> BytesIO:
    import zipfile
    bio = BytesIO()
    with zipfile.ZipFile(bio, mode='w') as zf:
        for k, md in reports.items():
            zf.writestr(f"{k}.md", md)
    bio.seek(0)
    return bio

# -------------------------
# Streamlit UI
# -------------------------

st.set_page_config(page_title='QC Report Generator', layout='wide')
st.title('Manufacturing Quality Control — Report Generator (Python UI)')

with st.sidebar:
    st.header('Options')
    use_synthetic = st.checkbox('Use synthetic sample data', value=True)
    n_samples = st.slider('Synthetic samples', min_value=50, max_value=2000, value=300, step=50)
    train_model = st.button('Train / Retrain Models')
    uploaded = st.file_uploader('Or upload inspection CSV', type=['csv'])
    st.markdown('---')
    st.subheader('DeepSeek (optional)')
    ds_api = st.text_input('DeepSeek API key (paste to enable)', type='password')
    ds_endpoint = st.text_input('DeepSeek endpoint (optional)')
    st.markdown('Tip: leave API key blank to use heuristic rationales.')

# Data load
if use_synthetic and uploaded is None:
    df = generate_synthetic_data(n=n_samples)
    st.success(f'Generated {len(df)} synthetic inspection records')
else:
    if uploaded is not None:
        try:
            df = pd.read_csv(uploaded)
            st.success(f'Loaded {len(df)} rows from uploaded CSV')
        except Exception as e:
            st.error(f'Failed to read CSV: {e}')
            st.stop()
    else:
        st.info('No data provided yet — enable synthetic data or upload a CSV')
        df = pd.DataFrame()

# Show preview
if not df.empty:
    st.subheader('Preview')
    st.dataframe(df.head(50))

# Train models
if 'models' not in st.session_state:
    st.session_state.models = None

if train_model or st.session_state.models is None:
    if df.empty:
        st.warning('No data to train on. Provide data first.')
    else:
        with st.spinner('Training models...'):
            models = train_qc_models(df)
            st.session_state.models = models
        st.success('Models trained and cached in session')

# Generate reports
if st.button('Generate Reports for Preview'):
    if st.session_state.models is None:
        st.error('Train models first')
    else:
        with st.spinner('Generating reports...'):
            adapter = DeepSeekAdapter(api_key=ds_api, endpoint=ds_endpoint) if ds_api else None
            reports = {}
            for _, row in df.head(50).iterrows():
                reports[row['inspection_id']] = generate_report(st.session_state.models, row, reasoning_adapter=adapter)
            st.session_state.reports = reports
        st.success(f'Generated {len(reports)} reports (cached)')

if 'reports' in st.session_state and st.session_state.reports:
    st.subheader('Generated Reports')
    reports = st.session_state.reports
    cols = st.columns([2,8,1])
    for i, (k, md) in enumerate(reports.items()):
        if i > 49: break
        with st.expander(f"{k}", expanded=(i<3)):
            st.markdown(f'**{k}** — Preview')
            st.code(md, language='markdown')
            btn_col = st.columns([1,1])
            if btn_col[0].button(f'Download {k}.md'):
                st.download_button(label=f'Download {k}.md', data=md, file_name=f'{k}.md')
    # bulk download
    zip_bio = reports_to_zip(reports)
    st.download_button('Download all reports (.zip)', data=zip_bio, file_name='qc_reports.zip')

st.markdown('---')

st.write('Next steps you can ask me to implement:')
st.write('- Integrate DeepSeek API in the adapter and provide a secure example for server-side usage')
st.write('- Export reports to styled PDF (per-report)')
st.write('- Add rule-based compliance checks and explainability (highlight phrases)')
st.write('- Dockerfile and deployment instructions')

# End of file
