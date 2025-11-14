# qc_report_streamlit_with_dashboard_and_pdf.py
"""
Streamlit-based Manufacturing Quality Control Report Generator
Includes:
 - Built-in standards
 - Matching/evaluation heuristics
 - TF-IDF + RandomForest models (trainable)
 - DeepSeekAdapter (server-side; put key in env or st.secrets)
 - Interactive standards compliance dashboard
 - Per-report styled PDF export and bulk PDF zip
"""

import os, re, json, textwrap
from io import BytesIO
from typing import List, Optional, Tuple, Dict, Any
from dataclasses import dataclass

import streamlit as st
import pandas as pd
import numpy as np
import requests
import matplotlib.pyplot as plt

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.model_selection import train_test_split

# -------------------------
# Utilities and dataclasses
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

def extract_first_number(s: str) -> Optional[float]:
    m = re.search(r"(-?\d+(?:[\.,]\d+)?)", s)
    if not m:
        return None
    num = m.group(1)
    return float(num.replace(',', '.'))

# -------------------------
# Standard rules (same set as you provided)
# -------------------------

def load_standard_rules() -> pd.DataFrame:
    rules = [
        {"standard_id":"ST-101","category":"Dimensional","component":"Front Left Door","rule_description":"Panel gap must be between 2.8 and 3.2 mm","min_value":2.8,"max_value":3.2,"unit":"mm","severity":"High","keywords":"panel gap,door,gap","compliance_logic":"numeric_range"},
        {"standard_id":"ST-102","category":"Dimensional","component":"Hood","rule_description":"Hood gap must be between 3.0 and 3.5 mm","min_value":3.0,"max_value":3.5,"unit":"mm","severity":"High","keywords":"hood gap,hood","compliance_logic":"numeric_range"},
        {"standard_id":"ST-103","category":"Dimensional","component":"Fender","rule_description":"Fender offset must be <= 2.0 mm","min_value":0.0,"max_value":2.0,"unit":"mm","severity":"Medium","keywords":"fender,offset","compliance_logic":"numeric_range"},
        {"standard_id":"ST-104","category":"Dimensional","component":"Headlamp","rule_description":"Headlamp alignment deviation must be < 1.0 degree","min_value":0.0,"max_value":1.0,"unit":"deg","severity":"High","keywords":"headlamp,alignment","compliance_logic":"numeric_range"},
        {"standard_id":"ST-201","category":"Paint","component":"Body paint","rule_description":"Surface roughness Ra must be <= 1.2","min_value":0.0,"max_value":1.2,"unit":"Ra","severity":"Medium","keywords":"paint,orange peel,ra","compliance_logic":"numeric_range"},
        {"standard_id":"ST-202","category":"Paint","component":"Body paint","rule_description":"Scratch depth must be <= 0.08 mm","min_value":0.0,"max_value":0.08,"unit":"mm","severity":"Medium","keywords":"scratch,depth","compliance_logic":"numeric_range"},
        {"standard_id":"ST-203","category":"Paint","component":"Paint booth","rule_description":"Dust nibs <= 2 per 0.5m2","min_value":0,"max_value":2,"unit":"count","severity":"Low","keywords":"dust nib,paint","compliance_logic":"numeric_range"},
        {"standard_id":"ST-204","category":"Paint","component":"Color","rule_description":"Color deviation Delta-E <= 0.5","min_value":0.0,"max_value":0.5,"unit":"deltaE","severity":"High","keywords":"color deviation,delta-e,color","compliance_logic":"numeric_range"},
        {"standard_id":"ST-301","category":"Weld","component":"Spot weld","rule_description":"Spot weld nugget diameter >= 5.0 mm","min_value":5.0,"max_value":9999.0,"unit":"mm","severity":"Critical","keywords":"weld,spot weld,nugget","compliance_logic":"numeric_min"},
        {"standard_id":"ST-302","category":"Weld","component":"Weld penetration","rule_description":"Weld penetration >= 90%","min_value":90.0,"max_value":100.0,"unit":"%","severity":"Critical","keywords":"penetration,weld penetration","compliance_logic":"numeric_min"},
        {"standard_id":"ST-303","category":"Weld","component":"Weld","rule_description":"Missing welds allowed 0","min_value":0,"max_value":0,"unit":"count","severity":"Critical","keywords":"missing weld,missing","compliance_logic":"exact_zero"},
        {"standard_id":"ST-401","category":"Torque","component":"Steering column","rule_description":"Steering column torque must be between 35 and 45 Nm","min_value":35.0,"max_value":45.0,"unit":"Nm","severity":"Critical","keywords":"steering torque,steering column,torque","compliance_logic":"numeric_range"},
        {"standard_id":"ST-402","category":"Torque","component":"Battery terminal","rule_description":"Battery terminal torque 6-8 Nm","min_value":6.0,"max_value":8.0,"unit":"Nm","severity":"High","keywords":"battery torque,terminal torque","compliance_logic":"numeric_range"},
        {"standard_id":"ST-403","category":"Torque","component":"Suspension lower arm","rule_description":"Suspension lower arm bolt torque 90-110 Nm","min_value":90.0,"max_value":110.0,"unit":"Nm","severity":"High","keywords":"suspension,lower arm,torque","compliance_logic":"numeric_range"},
        {"standard_id":"ST-404","category":"Torque","component":"Airbag module","rule_description":"Airbag module bolts 8-10 Nm","min_value":8.0,"max_value":10.0,"unit":"Nm","severity":"Critical","keywords":"airbag bolt,airbag torque","compliance_logic":"numeric_range"},
        {"standard_id":"ST-501","category":"Electrical","component":"Insulation","rule_description":"Insulation resistance >= 10 MΩ","min_value":10.0,"max_value":99999.0,"unit":"MΩ","severity":"High","keywords":"insulation,insulation resistance","compliance_logic":"numeric_min"},
        {"standard_id":"ST-502","category":"Electrical","component":"Harness","rule_description":"Voltage drop across harness <= 0.2 V","min_value":0.0,"max_value":0.2,"unit":"V","severity":"High","keywords":"voltage drop,harness","compliance_logic":"numeric_range"},
        {"standard_id":"ST-503","category":"Electrical","component":"Connector","rule_description":"Connector pull force between 40 and 80 N","min_value":40.0,"max_value":80.0,"unit":"N","severity":"Medium","keywords":"connector,pull force","compliance_logic":"numeric_range"},
        {"standard_id":"ST-504","category":"Electrical","component":"Shielding","rule_description":"EMI shielding continuity < 0.05 Ω","min_value":0.0,"max_value":0.05,"unit":"Ω","severity":"High","keywords":"shielding,emi continuity","compliance_logic":"numeric_range"},
        {"standard_id":"ST-601","category":"Powertrain","component":"Engine","rule_description":"Oil leak rate must be 0 mL/hr","min_value":0.0,"max_value":0.0,"unit":"mL/hr","severity":"Critical","keywords":"oil leak,leak","compliance_logic":"exact_zero"},
        {"standard_id":"ST-602","category":"Powertrain","component":"Intake","rule_description":"Intake manifold pressure between 90 and 110 kPa","min_value":90.0,"max_value":110.0,"unit":"kPa","severity":"High","keywords":"intake manifold,manifold pressure","compliance_logic":"numeric_range"},
        {"standard_id":"ST-603","category":"Powertrain","component":"Fuel line","rule_description":"Fuel line burr must be 0 mm","min_value":0.0,"max_value":0.0,"unit":"mm","severity":"Critical","keywords":"fuel burr,burr","compliance_logic":"exact_zero"},
        {"standard_id":"ST-701","category":"EV","component":"Battery connector","rule_description":"Battery connector corrosion index must be 0","min_value":0.0,"max_value":0.0,"unit":"index","severity":"Critical","keywords":"corrosion,battery connector","compliance_logic":"exact_zero"},
        {"standard_id":"ST-702","category":"EV","component":"HV insulation","rule_description":"High-voltage isolation resistance >= 500 MΩ","min_value":500.0,"max_value":99999.0,"unit":"MΩ","severity":"Critical","keywords":"hv insulation,high-voltage insulation","compliance_logic":"numeric_min"},
        {"standard_id":"ST-703","category":"EV","component":"Battery cells","rule_description":"Cell temperature variance <= 3 °C","min_value":0.0,"max_value":3.0,"unit":"°C","severity":"High","keywords":"cell temperature,temperature variance","compliance_logic":"numeric_range"},
        {"standard_id":"ST-801","category":"ADAS","component":"Radar","rule_description":"Radar sensor angle offset between -0.5 and 0.5 degrees","min_value":-0.5,"max_value":0.5,"unit":"°","severity":"High","keywords":"radar,angle offset","compliance_logic":"numeric_range"},
        {"standard_id":"ST-802","category":"ADAS","component":"Camera","rule_description":"Camera focus deviation <= 1.0 pixels","min_value":0.0,"max_value":1.0,"unit":"pixels","severity":"Medium","keywords":"camera,focus deviation","compliance_logic":"numeric_range"},
        {"standard_id":"ST-803","category":"ADAS","component":"Lidar","rule_description":"Lidar misalignment between -0.3 and 0.3 degrees","min_value":-0.3,"max_value":0.3,"unit":"°","severity":"High","keywords":"lidar,misalignment","compliance_logic":"numeric_range"},
        {"standard_id":"ST-901","category":"General","component":"Surface defect","rule_description":"No visible deep scratches or burrs causing safety issues","min_value":None,"max_value":None,"unit":"","severity":"High","keywords":"scratch,burr,deep scratch","compliance_logic":"keyword_flag"},
        {"standard_id":"ST-902","category":"General","component":"Assembly","rule_description":"No loose connectors causing intermittent contact","min_value":None,"max_value":None,"unit":"","severity":"Critical","keywords":"loose connector,intermittent contact,loose","compliance_logic":"keyword_flag"},
    ]
    df = pd.DataFrame(rules)
    for c in ["standard_id","category","component","rule_description","min_value","max_value","unit","severity","keywords","compliance_logic"]:
        if c not in df.columns:
            df[c] = None
    return df

# -------------------------
# Matching & compliance engine
# -------------------------

def match_standards_for_row(row: pd.Series, standards: pd.DataFrame) -> pd.DataFrame:
    txt = ' '.join([str(row.get('inspection_summary','')), str(row.get('defect_description','')), str(row.get('standard_reference',''))]).lower()
    matches = []
    for _, s in standards.iterrows():
        keys = [k.strip() for k in (s['keywords'] or '').split(',') if k.strip()]
        if not keys:
            continue
        for k in keys:
            if k in txt:
                matches.append(s.to_dict()); break
    return pd.DataFrame(matches)

def evaluate_compliance_against_standard(row: pd.Series, standard: Dict[str, Any]) -> Tuple[str, str]:
    logic = standard.get('compliance_logic')
    sd_min = standard.get('min_value')
    sd_max = standard.get('max_value')
    unit = standard.get('unit') or ''
    combined = ' '.join([str(row.get('inspection_summary','')), str(row.get('defect_description','')), str(row.get('standard_reference',''))])
    num = extract_first_number(combined)
    if logic == 'numeric_range':
        if num is None:
            return ('Conditional', f"Standard {standard['standard_id']} expects numeric measurement ({standard['rule_description']}); no numeric value found in inspection text.")
        if sd_min is not None and sd_max is not None:
            if sd_min <= num <= sd_max:
                return ('Pass', f"Measured {num} {unit} within required range [{sd_min}, {sd_max}].")
            else:
                return ('Fail', f"Measured {num} {unit} outside required range [{sd_min}, {sd_max}].")
    elif logic == 'numeric_min':
        if num is None:
            return ('Conditional', f"Standard {standard['standard_id']} expects numeric measurement >= {sd_min}; no numeric value found.")
        if num >= sd_min:
            return ('Pass', f"Measured {num} {unit} >= required minimum {sd_min}.")
        else:
            return ('Fail', f"Measured {num} {unit} < required minimum {sd_min}.")
    elif logic == 'exact_zero':
        keywords = (standard.get('keywords') or '').split(',')
        txt = combined.lower()
        for k in keywords:
            if k.strip() and k.strip() in txt:
                return ('Fail', f"Detected keyword '{k.strip()}' which violates exact-zero requirement.")
        return ('Pass', f"No violating keywords found for {standard['standard_id']}.")
    elif logic == 'keyword_flag':
        keywords = (standard.get('keywords') or '').split(',')
        txt = combined.lower()
        for k in keywords:
            if k.strip() and k.strip() in txt:
                return ('Fail', f"Detected keyword '{k.strip()}' matching requirement {standard['standard_id']}.")
        return ('Pass', f"No keywords matching {standard['standard_id']}.")
    if any(w in combined.lower() for w in ('exceed','borderline','burr','leak')):
        return ('Fail', "Heuristic: text indicates an out-of-spec condition.")
    return ('Unknown', 'No automated rule applied.')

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
    actions_lists = df['recommended_actions'].apply(lambda s: json.loads(s) if isinstance(s, str) else (s if isinstance(s, list) else []))
    all_actions = [a for sub in actions_lists for a in sub]
    if len(all_actions) == 0:
        top_actions = []
    else:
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
    if len(top_actions) > 0:
        y_actions = dataset[top_actions]
    else:
        y_actions = pd.DataFrame(index=dataset.index)
    stratify_arg = y_compliance if len(y_compliance.value_counts()) > 1 and y_compliance.value_counts().min() > 1 else None
    if stratify_arg is not None:
        X_train, X_test, y_c_train, y_c_test = train_test_split(X, y_compliance, test_size=0.2, random_state=random_state, stratify=stratify_arg)
        if not y_actions.empty:
            _, _, y_a_train, y_a_test = train_test_split(X, y_actions, test_size=0.2, random_state=random_state)
    else:
        X_train, X_test, y_c_train, y_c_test = train_test_split(X, y_compliance, test_size=0.2, random_state=random_state)
        if not y_actions.empty:
            _, _, y_a_train, y_a_test = train_test_split(X, y_actions, test_size=0.2, random_state=random_state)
    vect = TfidfVectorizer(ngram_range=(1,2), max_features=2000)
    X_train_vec = vect.fit_transform(X_train)
    X_test_vec = vect.transform(X_test)
    comp_clf = RandomForestClassifier(n_estimators=150, random_state=random_state)
    comp_clf.fit(X_train_vec, y_c_train)
    models = QCModels()
    models.vectorizer = vect
    models.compliance_clf = comp_clf
    if not y_actions.empty:
        actions_clf = MultiOutputClassifier(RandomForestClassifier(n_estimators=100, random_state=random_state))
        actions_clf.fit(X_train_vec, y_a_train)
        models.actions_clf = actions_clf
        models.action_labels = top_actions
    else:
        models.actions_clf = None
        models.action_labels = []
    return models

# -------------------------
# DeepSeek adapter
# -------------------------
class DeepSeekAdapter:
    def __init__(self, api_key: Optional[str] = None, endpoint: Optional[str] = None, timeout: int = 8):
        self.api_key = api_key or (st.secrets.get('DEEPSEEK_API_KEY') if hasattr(st, 'secrets') else None) or os.environ.get('DEEPSEEK_API_KEY')
        self.endpoint = endpoint or (st.secrets.get('DEEPSEEK_ENDPOINT') if hasattr(st, 'secrets') else None) or os.environ.get('DEEPSEEK_ENDPOINT')
        self.timeout = timeout

    def predict(self, prompt: str, max_tokens: int = 256) -> str:
        if not self.api_key:
            raise RuntimeError('DeepSeek API key not configured. Set st.secrets["DEEPSEEK_API_KEY"] or env var DEEPSEEK_API_KEY')
        if not self.endpoint:
            raise RuntimeError('DeepSeek endpoint not configured. Provide endpoint or set st.secrets["DEEPSEEK_ENDPOINT"]')
        headers = {'Authorization': f'Bearer {self.api_key}', 'Content-Type': 'application/json'}
        payload = {'prompt': prompt, 'max_tokens': max_tokens}
        resp = requests.post(self.endpoint, headers=headers, json=payload, timeout=self.timeout)
        resp.raise_for_status()
        data = resp.json()
        # adapt
        if isinstance(data, dict):
            if 'text' in data:
                return data['text']
            if 'choices' in data and isinstance(data['choices'], list) and len(data['choices'])>0 and 'text' in data['choices'][0]:
                return data['choices'][0]['text']
            if 'result' in data and isinstance(data['result'], str):
                return data['result']
        return json.dumps(data)

# -------------------------
# Reporting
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

## Relevant Standard Matches
{standard_matches_md}

## Predicted Compliance Status
**{predicted_compliance}**

## Recommended Actions
{recommended_actions_md}

## Explanation / Rationale
{rationale}

---
''')

def generate_report(models: QCModels, row: pd.Series, standards: pd.DataFrame, reasoning_adapter: Optional[DeepSeekAdapter] = None) -> str:
    text = normalize_text((row.get('inspection_summary','') or '') + ' ' + (row.get('defect_description','') or '') + ' ' + (row.get('standard_reference','') or ''))
    vec = models.vectorizer.transform([text]) if models.vectorizer is not None else None
    pred_compliance = models.compliance_clf.predict(vec)[0] if models.compliance_clf is not None else 'unknown'
    if models.actions_clf is not None and models.action_labels:
        pred_actions_binary = models.actions_clf.predict(vec)[0]
        preds = [label for label, flag in zip(models.action_labels, pred_actions_binary) if flag]
    else:
        preds = []
    if not preds:
        preds = ['no action required']
    recommended_actions_md = '\n'.join([f"- {p}" for p in preds])

    matched = match_standards_for_row(row, standards)
    if matched.empty:
        standard_matches_md = "No matching standard found by keyword."
        standards_eval = [(None, 'Unknown', 'No standard matched')]
    else:
        rows = []; standards_eval = []
        for _, s in matched.iterrows():
            res, expl = evaluate_compliance_against_standard(row, s.to_dict())
            standards_eval.append((s['standard_id'], res, expl, s['rule_description'], s['severity']))
            rows.append(f"- **{s['standard_id']}** ({s['component']}): {res} — {expl}")
        standard_matches_md = '\n'.join(rows)

    if reasoning_adapter is not None and reasoning_adapter.api_key:
        prompt = (
            f"Inspection summary: {row.get('inspection_summary','')}\n"
            f"Defect: {row.get('defect_description','')}\n"
            f"Standard matches and evaluations: {json.dumps(standards_eval)}\n"
            f"Predicted compliance (ML): {pred_compliance}\n"
            f"Predicted recommended actions (ML): {json.dumps(preds)}\n"
            "Provide a concise (2-4 sentence) rationale tying the defect to the compliance outcome and recommended actions."
        )
        try:
            rationale = reasoning_adapter.predict(prompt)
        except Exception as e:
            rationale = f"Automated rationale not available (DeepSeek error: {e}). Heuristic applied."
    else:
        if matched.empty:
            rationale = f"Heuristic rationale: No standard matched; ML predicted {pred_compliance}. Actions: {', '.join(preds)}."
        else:
            top = standards_eval[0]
            rationale = f"Rule {top[0]} evaluated as {top[1]}. {top[2]} ML predicted {pred_compliance}. Recommended actions: {', '.join(preds)}."

    report = REPORT_TEMPLATE.format(
        inspection_id=row.get('inspection_id','NA'),
        product_line=row.get('product_line','NA') if 'product_line' in row else row.get('vehicle_model','NA'),
        inspector=row.get('inspector','NA'),
        timestamp=row.get('timestamp','NA'),
        inspection_summary=row.get('inspection_summary',''),
        defect_description=row.get('defect_description',''),
        standard_matches_md=standard_matches_md,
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
# Aggregation helper for dashboard
# -------------------------
@st.cache_data
def compute_standard_evaluations(df: pd.DataFrame, standards: pd.DataFrame) -> pd.DataFrame:
    records = []
    for _, r in df.iterrows():
        matched = match_standards_for_row(r, standards)
        if matched.empty:
            records.append({
                'inspection_id': r.get('inspection_id'),
                'timestamp': r.get('timestamp'),
                'product_line': r.get('product_line', r.get('vehicle_model')),
                'inspector': r.get('inspector'),
                'standard_id': None,
                'standard_severity': None,
                'standard_category': None,
                'eval_result': 'NoMatch',
                'eval_explanation': 'No standard matched'
            })
        else:
            for _, s in matched.iterrows():
                res, expl = evaluate_compliance_against_standard(r, s.to_dict())
                records.append({
                    'inspection_id': r.get('inspection_id'),
                    'timestamp': r.get('timestamp'),
                    'product_line': r.get('product_line', r.get('vehicle_model')),
                    'inspector': r.get('inspector'),
                    'standard_id': s['standard_id'],
                    'standard_severity': s['severity'],
                    'standard_category': s['category'],
                    'eval_result': res,
                    'eval_explanation': expl
                })
    return pd.DataFrame(records)

# -------------------------
# PDF renderer (reportlab)
# -------------------------
def render_markdown_to_pdf_bytes(md_text: str, title: str = 'QC Report') -> bytes:
    """
    Lightweight markdown -> styled PDF (reportlab). Not full markdown support,
    but suitable for headings, bullets, paragraphs and bold lines.
    """
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
        from reportlab.lib.units import mm
        from reportlab.lib.enums import TA_CENTER
    except Exception as e:
        raise RuntimeError(f"reportlab is required for PDF export. Install with `pip install reportlab`. Detail: {e}")

    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=18*mm, leftMargin=18*mm, topMargin=18*mm, bottomMargin=18*mm)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name='TitleCenter', parent=styles['Title'], alignment=TA_CENTER))
    styles.add(ParagraphStyle(name='Heading', parent=styles['Heading2'], spaceBefore=6, spaceAfter=4))
    styles.add(ParagraphStyle(name='Body', parent=styles['BodyText'], spaceAfter=6))

    elems = []
    elems.append(Paragraph(title, styles['TitleCenter']))
    elems.append(Spacer(1, 6))

    for line in md_text.splitlines():
        if not line.strip():
            elems.append(Spacer(1,6)); continue
        if line.startswith('# '):
            elems.append(Paragraph(line.lstrip('# ').strip(), styles['Heading']))
        elif line.startswith('## '):
            elems.append(Paragraph(line.lstrip('# ').strip(), styles['Heading']))
        elif line.startswith('- '):
            elems.append(Paragraph('\u2022 ' + line.lstrip('- ').strip(), styles['Body']))
        elif line.startswith('**') and line.endswith('**'):
            elems.append(Paragraph(f"<b>{line.strip('* ')}</b>", styles['Body']))
        else:
            safe = line.replace('&', '&amp;')
            elems.append(Paragraph(safe, styles['Body']))

    doc.build(elems)
    buffer.seek(0)
    return buffer.read()

def reports_pdfs_to_zip(reports_dict: dict) -> BytesIO:
    import zipfile
    bio = BytesIO()
    with zipfile.ZipFile(bio, mode='w') as zf:
        for k, md in reports_dict.items():
            try:
                pdf_bytes = render_markdown_to_pdf_bytes(md, title=k)
                zf.writestr(f"{k}.pdf", pdf_bytes)
            except Exception:
                # fallback: store the md as .txt if PDF fails
                zf.writestr(f"{k}.txt", md.encode('utf-8'))
    bio.seek(0)
    return bio

# -------------------------
# Streamlit UI
# -------------------------
st.set_page_config(page_title='QC Report Generator (Dashboard + PDF)', layout='wide')
st.title('Manufacturing Quality Control — Report Generator (Dashboard + PDF)')

with st.sidebar:
    st.header('Options')
    use_synthetic = st.checkbox('Use synthetic car inspection sample data', value=True)
    n_samples = st.slider('Synthetic samples', min_value=50, max_value=2000, value=200, step=50)
    train_model = st.button('Train / Retrain Models')
    uploaded = st.file_uploader('Or upload inspection CSV', type=['csv'])
    st.markdown('---')
    st.subheader('Standards')
    st.write('Using built-in company standards (Option A). You may upload your own standards CSV/JSON.')
    uploaded_standards = st.file_uploader('Upload standards (CSV or JSON)', type=['csv','json'])
    st.markdown('---')
    st.subheader('DeepSeek (optional)')
    st.write('API key should be set in Streamlit secrets or env var DEEPSEEK_API_KEY. Use endpoint field only if your DeepSeek provider requires a custom URL.')
    ds_api = st.text_input('DeepSeek API key (optional - paste for one-off use)', type='password')
    ds_endpoint = st.text_input('DeepSeek endpoint (optional)', value='')
    st.markdown('Tip: prefer Streamlit Secrets or env vars for production. Leaving API key blank will use heuristic rationales.')

# Load/generate data
if use_synthetic and uploaded is None:
    def generate_car_inspections_small(n=200, seed=42):
        rng = np.random.RandomState(seed)
        vehicle_models = ["Sedan-S1","SUV-X1","EV-E1","Truck-T1"]
        inspectors = ["Ravi","Priya","Chen","Omar","Lina"]
        standards_text = "IATF16949: ..."
        defect_templates = [
            'panel gap exceeds spec at front left door 3.5mm',
            'paint run and orange peel on rear quarter panel',
            'loose connector at ABS harness, intermittent contact',
            'spot weld missing at lower subframe mount',
            'assembly torque under-spec at steering column clamp 29 Nm',
            'minor oil leak from engine cover gasket',
            'battery connector corrosion risk in EV module',
            'misaligned sensor mount affecting ADAS calibration',
            'insulation rub through on wiring loom',
            'excessive burr near fuel line routing'
        ]
        rows = []
        base = 10000
        for i in range(n):
            defect = rng.choice(defect_templates)
            model = rng.choice(vehicle_models)
            inspector = rng.choice(inspectors)
            timestamp = pd.Timestamp('2025-10-01') + pd.Timedelta(days=int(rng.randint(0,44)), hours=int(rng.randint(6,18)))
            if any(k in defect for k in ['exceeds','under-spec','missing','loose','leak','corrosion','burr']):
                compliance = 'non-compliant' if rng.rand() < 0.7 else 'conditional'
            elif 'paint' in defect:
                compliance = 'conditional' if rng.rand() < 0.6 else 'non-compliant'
            else:
                compliance = 'compliant' if rng.rand() < 0.7 else 'conditional'
            if compliance == 'non-compliant':
                actions = ['containment: hold batch and re-inspect', 'repair']
            elif compliance == 'conditional':
                actions = ['containment: hold batch and re-inspect']
            else:
                actions = ['no action required']
            rows.append({
                'inspection_id': f'CAR-INSP-{base + i}',
                'vehicle_model': model,
                'product_line': model,
                'inspector': inspector,
                'timestamp': timestamp.isoformat(),
                'inspection_summary': f'Observed {defect} at station {rng.randint(1,40)}.',
                'defect_description': defect,
                'standard_reference': standards_text,
                'compliance': compliance,
                'recommended_actions': json.dumps(actions)
            })
        return pd.DataFrame(rows)
    df = generate_car_inspections_small(n=n_samples)
    st.success(f'Generated {len(df)} synthetic inspection records')
else:
    if uploaded is not None:
        try:
            df = pd.read_csv(uploaded)
            st.success(f'Loaded {len(df)} rows from uploaded CSV')
        except Exception as e:
            st.error(f'Failed to read CSV: {e}'); st.stop()
    else:
        st.info('No data provided yet — enable synthetic data or upload a CSV')
        df = pd.DataFrame()

# Load standards
if uploaded_standards is not None:
    try:
        if uploaded_standards.name.lower().endswith('.json'):
            standards = pd.read_json(uploaded_standards)
        else:
            standards = pd.read_csv(uploaded_standards)
        st.success('Loaded standards from uploaded file')
    except Exception as e:
        st.error(f'Failed to read standards file: {e} — falling back to built-in standards')
        standards = load_standard_rules()
else:
    standards = load_standard_rules()

# Sidebar downloads of standards
if not standards.empty:
    st.sidebar.markdown('---')
    st.sidebar.write('Standards dataset ready')
    st.sidebar.download_button('Download standards CSV', data=standards.to_csv(index=False), file_name='company_standards.csv')
    st.sidebar.download_button('Download standards JSON', data=standards.to_json(orient='records'), file_name='company_standards.json')

# Previews
if not df.empty:
    st.subheader('Preview Inspections')
    st.dataframe(df.head(50))
if not standards.empty:
    with st.expander('Preview Standards (first 20)'):
        st.dataframe(standards.head(20))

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

# Generate reports (ML + heuristic + DeepSeek)
if st.button('Generate Reports for Preview'):
    if st.session_state.models is None:
        st.error('Train models first')
    else:
        with st.spinner('Generating reports...'):
            adapter = DeepSeekAdapter(api_key=ds_api, endpoint=ds_endpoint) if (ds_api or ds_endpoint) else DeepSeekAdapter()
            reports = {}
            for _, row in df.head(100).iterrows():
                reports[row['inspection_id']] = generate_report(st.session_state.models, row, standards, reasoning_adapter=adapter)
            st.session_state.reports = reports
        st.success(f'Generated {len(reports)} reports (cached)')

# Display reports + PDF export
if 'reports' in st.session_state and st.session_state.reports:
    st.subheader('Generated Reports')
    reports = st.session_state.reports

    # Show each report with download options
    for i, (k, md) in enumerate(reports.items()):
        if i > 199: break
        with st.expander(f"{k}", expanded=(i < 6)):
            st.markdown(f'**{k}** — Preview')
            st.code(md, language='markdown')

            col_a, col_b, col_c = st.columns([1,1,1])
            # Download raw markdown
            col_a.download_button(label=f"Download {k}.md", data=md, file_name=f"{k}.md")
            # Per-report PDF (generate bytes on demand)
            try:
                pdf_bytes = render_markdown_to_pdf_bytes(md, title=k)
                col_b.download_button(label=f"Download {k}.pdf", data=pdf_bytes, file_name=f"{k}.pdf", mime='application/pdf')
            except Exception as e:
                col_b.warning(f"PDF export unavailable: {e}")
            # Quick action: show standard matches (parsed)
            col_c.button(f'Inspect {k} (open preview)')

    # Bulk: markdown zip
    zip_md = reports_to_zip(reports)
    st.download_button('Download all reports (.zip of .md)', data=zip_md, file_name='qc_reports_md.zip')

    # Bulk: generate PDFs ZIP (this may take a moment)
    if st.button('Generate and Download all reports as PDFs (.zip)'):
        with st.spinner('Rendering PDFs...'):
            try:
                zip_pdfs = reports_pdfs_to_zip(reports)
                st.download_button('Download all reports as PDFs (.zip)', data=zip_pdfs, file_name='qc_reports_pdfs.zip')
            except Exception as e:
                st.error(f'Failed to render PDFs: {e}')

st.markdown('---')

# -------------------------
# Standards Compliance Dashboard UI (same as earlier)
# -------------------------
st.header('Standards Compliance Dashboard')
col1, col2 = st.columns([1,3])
with col1:
    st.subheader('Filters')
    categories = ['All'] + sorted(list(standards['category'].dropna().unique()))
    selected_category = st.selectbox('Category', categories, index=0)
    severities = ['All'] + sorted(list(standards['severity'].dropna().unique()))
    selected_severity = st.selectbox('Standard Severity', severities, index=0)
    compliance_options = ['Pass','Fail','Conditional','Unknown','NoMatch']
    selected_eval = st.multiselect('Evaluation result (clip to filter)', options=['All'] + compliance_options, default=['All'])
    if not df.empty and 'timestamp' in df.columns:
        try:
            df['timestamp_dt'] = pd.to_datetime(df['timestamp'])
            min_ts = df['timestamp_dt'].min()
            max_ts = df['timestamp_dt'].max()
            start_dt, end_dt = st.date_input('Date range', value=[min_ts.date(), max_ts.date()])
        except Exception:
            start_dt, end_dt = None, None
    else:
        start_dt, end_dt = None, None

with col2:
    st.subheader('Overview')
    if df.empty:
        st.info('No inspection data to show in dashboard. Provide or generate data first.')
    else:
        evals = compute_standard_evaluations(df, standards)
        filt = pd.Series(True, index=evals.index)
        if selected_category and selected_category != 'All':
            filt &= evals['standard_category'] == selected_category
        if selected_severity and selected_severity != 'All':
            filt &= evals['standard_severity'] == selected_severity
        if start_dt and end_dt:
            try:
                start_ts = pd.Timestamp(start_dt)
                end_ts = pd.Timestamp(end_dt) + pd.Timedelta(days=1)
                filt &= pd.to_datetime(evals['timestamp']).between(start_ts, end_ts)
            except Exception:
                pass
        if selected_eval and 'All' not in selected_eval:
            filt &= evals['eval_result'].isin(selected_eval)
        subset = evals[filt]

        st.write(f"Total inspections considered: **{df['inspection_id'].nunique()}**")
        st.write(f"Standards evaluations (rows): **{len(evals)}**, filtered: **{len(subset)}**")

        comp_counts = subset['eval_result'].value_counts().reindex(['Pass','Fail','Conditional','Unknown','NoMatch']).fillna(0)
        fig1, ax1 = plt.subplots(figsize=(6,3))
        comp_counts.plot(kind='bar', ax=ax1)
        ax1.set_title('Standards Evaluation Distribution')
        ax1.set_ylabel('Count')
        st.pyplot(fig1)

        fails = subset[subset['eval_result']=='Fail']
        if not fails.empty:
            sev_counts = fails['standard_severity'].value_counts()
            fig2, ax2 = plt.subplots(figsize=(6,3))
            sev_counts.plot(kind='bar', ax=ax2)
            ax2.set_title('Failures by Standard Severity')
            ax2.set_ylabel('Fail Count')
            st.pyplot(fig2)
        else:
            st.info('No Fail records in current filter.')

        top_fail_stds = fails['standard_id'].value_counts().head(10)
        if not top_fail_stds.empty:
            st.subheader('Top failing standards')
            st.table(top_fail_stds.rename_axis('standard_id').reset_index(name='fail_count'))

        try:
            subset['timestamp_dt'] = pd.to_datetime(subset['timestamp'])
            timeseries = subset[subset['eval_result']=='Fail'].groupby(subset['timestamp_dt'].dt.date).size()
            if not timeseries.empty:
                fig3, ax3 = plt.subplots(figsize=(8,3))
                timeseries.plot(ax=ax3)
                ax3.set_title('Daily Failures (by date)')
                ax3.set_ylabel('Fail Count')
                ax3.set_xlabel('Date')
                st.pyplot(fig3)
        except Exception:
            pass

# -------------------------
# Overall inspection summary
# -------------------------
st.header('Overall Inspection Summary')
if df.empty:
    st.info('No inspection data yet. Generate or upload data to view summary.')
else:
    if 'compliance' in df.columns:
        comp_counts = df['compliance'].value_counts()
        st.subheader('Dataset Compliance Summary')
        fig4, ax4 = plt.subplots(figsize=(6,3))
        comp_counts.plot(kind='bar', ax=ax4)
        ax4.set_title('Inspection Compliance (reported)')
        ax4.set_ylabel('Count')
        st.pyplot(fig4)

    st.subheader('Inspections by Product Line')
    by_line = df.groupby(df['product_line'].fillna(df.get('vehicle_model','Unknown'))).size().sort_values(ascending=False)
    fig5, ax5 = plt.subplots(figsize=(8,3))
    by_line.plot(kind='bar', ax=ax5)
    ax5.set_ylabel('Inspection Count')
    st.pyplot(fig5)

    st.subheader('Top Defect Keywords')
    words = pd.Series(' '.join(df['defect_description'].fillna('').astype(str)).lower().split())
    common = words[~words.isin(['the','and','at','in','on','of','a','an'])].value_counts().head(20)
    st.table(common.rename_axis('word').reset_index(name='count'))

st.markdown('---')
st.write('Next steps you can ask me to implement:')
st.write('- Persist models to disk (joblib) and reload on start')
st.write('- More advanced PDF styling (logo, headers/footers, page numbers)')
st.write('- Cloud persistence (S3) or scheduled email reports')
