# qc_report_streamlit_full.py
"""
Complete Streamlit app:
- Standards + matching
- Heuristic compliance evaluation
- Trainable TF-IDF + RandomForest models
- DeepSeekAdapter (server-side)
- Interactive dashboard + charts
- Per-report PDF export + bulk PDF zip
- Advanced Overall Summary PDF (logo, header/footer, page numbers) embedding many charts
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
# Built-in standards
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
# Matching & evaluation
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
            return ('Conditional', f"Standard {standard['standard_id']} expects numeric measurement ({standard['rule_description']}); no numeric value found.")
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
# Modeling helpers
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
    top_actions = list(pd.Series(all_actions).value_counts().head(10).index) if len(all_actions) else []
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
    y_actions = dataset[top_actions] if len(top_actions) else pd.DataFrame(index=dataset.index)
    stratify_arg = y_compliance if len(y_compliance.value_counts()) > 1 and y_compliance.value_counts().min() > 1 else None
    if stratify_arg is not None:
        X_train, X_test, y_c_train, y_c_test = train_test_split(X, y_compliance, test_size=0.2, random_state=random_state, stratify=stratify_arg)
    else:
        X_train, X_test, y_c_train, y_c_test = train_test_split(X, y_compliance, test_size=0.2, random_state=random_state)
    vect = TfidfVectorizer(ngram_range=(1,2), max_features=2000)
    X_train_vec = vect.fit_transform(X_train)
    comp_clf = RandomForestClassifier(n_estimators=150, random_state=random_state)
    comp_clf.fit(X_train_vec, y_c_train)
    models = QCModels()
    models.vectorizer = vect
    models.compliance_clf = comp_clf
    if not y_actions.empty:
        actions_clf = MultiOutputClassifier(RandomForestClassifier(n_estimators=100, random_state=random_state))
        actions_clf.fit(X_train_vec, y_actions.loc[X_train.index])
        models.actions_clf = actions_clf
        models.action_labels = top_actions
    else:
        models.actions_clf = None
        models.action_labels = []
    return models

# -------------------------
# DeepSeek Adapter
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
        if isinstance(data, dict):
            if 'text' in data: return data['text']
            if 'choices' in data and isinstance(data['choices'], list) and len(data['choices'])>0 and 'text' in data['choices'][0]:
                return data['choices'][0]['text']
            if 'result' in data and isinstance(data['result'], str): return data['result']
        return json.dumps(data)

# -------------------------
# Reporting & PDF helpers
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
    preds = []
    if models.actions_clf is not None and models.action_labels:
        pred_actions_binary = models.actions_clf.predict(vec)[0]
        preds = [label for label, flag in zip(models.action_labels, pred_actions_binary) if flag]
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

# Simple markdown -> PDF renderer (reportlab)
def render_markdown_to_pdf_bytes(md_text: str, title: str = 'QC Report') -> bytes:
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
        from reportlab.lib.units import mm
        from reportlab.lib.enums import TA_CENTER
    except Exception as e:
        raise RuntimeError(f"reportlab required for PDF export. Install with `pip install reportlab`. Detail: {e}")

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
                zf.writestr(f"{k}.txt", md.encode('utf-8') if isinstance(md, str) else md)
    bio.seek(0)
    return bio

def reports_to_zip(reports_dict: dict) -> BytesIO:
    """Create an in-memory ZIP file containing markdown reports."""
    import zipfile
    bio = BytesIO()
    with zipfile.ZipFile(bio, mode='w', compression=zipfile.ZIP_DEFLATED) as zf:
        for k, md in reports_dict.items():
            data = md.encode('utf-8') if isinstance(md, str) else md
            fname = f"{k}.md"
            zf.writestr(fname, data)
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
# Advanced Overall Summary PDF with logo/header/footer/page numbers
# -------------------------
def render_overall_summary_pdf_advanced(
    df: pd.DataFrame,
    evals: pd.DataFrame,
    standards: pd.DataFrame,
    title: str = 'QC — Overall Inspection Summary',
    logo_bytes: Optional[bytes] = None
) -> bytes:
    """
    Colored Advanced overall-summary PDF (Automotive OEM Blue theme).
    - Page 1: Findings (table + 1-2 line summary)
    - Page 2: Compliance status (full-width colored header + table + summary)
    - Page 3: Recommended actions (full-width colored header + table + summary)
    - Following pages: compact 2-column grid of charts (minimal gaps)
    Returns PDF bytes.
    """
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.platypus import (
            BaseDocTemplate, Frame, PageTemplate, Paragraph, Spacer, Image, Table, PageBreak
        )
        from reportlab.lib.units import mm
        from reportlab.lib.enums import TA_CENTER, TA_LEFT
        from reportlab.lib.utils import ImageReader
        from reportlab.lib import colors
    except Exception as e:
        raise RuntimeError("reportlab required. Install with `pip install reportlab`. Detail: " + str(e))

    # Theme colors (Automotive OEM Blue)
    PRIMARY = colors.HexColor('#003087')    # deep OEM blue
    SECONDARY = colors.HexColor('#005EB8')  # supporting blue
    ACCENT = colors.HexColor('#00A3E0')     # bright accent
    HEADER_BG = colors.HexColor('#EAF3FF')  # light blue header background
    TABLE_HEADER_BG = colors.HexColor('#DCEEFF')
    KPI_BG = colors.HexColor('#005EB8')
    KPI_TEXT = colors.white
    SEV_COLORS = {
        'Critical': colors.HexColor('#D32F2F'),  # red
        'High': colors.HexColor('#F57C00'),      # orange
        'Medium': colors.HexColor('#FBC02D'),    # yellow
        'Low': colors.HexColor('#2E7D32')        # green
    }

    def fig_to_png_buf(fig):
        buf = BytesIO()
        try:
            fig.tight_layout()
        except Exception:
            pass
        fig.savefig(buf, format='png', dpi=150, bbox_inches='tight')
        plt.close(fig)
        buf.seek(0)
        return buf

    def safe_series(colname):
        if colname in df.columns and not df[colname].isna().all():
            return df[colname].dropna().astype(str)
        return pd.Series(dtype=str)

    # Build charts and aggregates
    images = []
    thumbs = {}
    rec_actions_counts = None

    try:
        comp_ser = safe_series('compliance')
        if not comp_ser.empty:
            comp_counts = comp_ser.value_counts()
            fig, ax = plt.subplots(figsize=(4,2))
            comp_counts.plot(kind='bar', ax=ax)
            ax.set_title('Compliance distribution'); ax.set_ylabel('Count'); ax.set_xlabel('')
            buf = fig_to_png_buf(fig)
            images.append(('Compliance distribution', buf)); thumbs['compliance'] = buf
        else:
            comp_counts = pd.Series(dtype=int)

        prod_col = 'product_line' if 'product_line' in df.columns else ('vehicle_model' if 'vehicle_model' in df.columns else None)
        if prod_col:
            by_line = df.groupby(df[prod_col].fillna('Unknown')).size().sort_values(ascending=False)
            fig, ax = plt.subplots(figsize=(5,2))
            by_line.plot(kind='bar', ax=ax)
            ax.set_title('Inspections by product line')
            buf = fig_to_png_buf(fig)
            images.append(('Inspections by product line', buf)); thumbs['by_line'] = buf

        if 'inspector' in df.columns:
            by_inspector = df['inspector'].value_counts().sort_values(ascending=False)
            fig, ax = plt.subplots(figsize=(4,2))
            by_inspector.plot(kind='bar', ax=ax)
            ax.set_title('Inspections by inspector')
            buf = fig_to_png_buf(fig)
            images.append(('Inspections by inspector', buf)); thumbs['by_inspector'] = buf

        if isinstance(evals, pd.DataFrame) and not evals.empty:
            fails = evals[evals['eval_result']=='Fail']
            if not fails.empty:
                sev_counts = fails['standard_severity'].value_counts()
                fig, ax = plt.subplots(figsize=(4,2))
                sev_counts.plot(kind='bar', ax=ax)
                ax.set_title('Failures by severity')
                buf = fig_to_png_buf(fig)
                images.append(('Failures by severity', buf)); thumbs['fail_sev'] = buf

                top_fail_stds = fails['standard_id'].value_counts().head(20)
                if not top_fail_stds.empty:
                    fig, ax = plt.subplots(figsize=(6,2.2))
                    top_fail_stds.plot(kind='bar', ax=ax)
                    ax.set_title('Top failing standards')
                    buf = fig_to_png_buf(fig)
                    images.append(('Top failing standards', buf)); thumbs['top_fail_stds'] = buf

                try:
                    fails_ts = fails.copy()
                    fails_ts['timestamp_dt'] = pd.to_datetime(fails_ts['timestamp'])
                    ts = fails_ts.groupby(fails_ts['timestamp_dt'].dt.date).size()
                    if not ts.empty:
                        fig, ax = plt.subplots(figsize=(6,2.2))
                        ts.plot(ax=ax)
                        ax.set_title('Daily failures')
                        buf = fig_to_png_buf(fig)
                        images.append(('Daily failures', buf)); thumbs['daily'] = buf
                except Exception:
                    pass

        words = pd.Series(' '.join(df['defect_description'].fillna('').astype(str)).lower().split())
        if not words.empty:
            stop = set(['the','and','at','in','on','of','a','an','to','for','is','with'])
            common = words[~words.isin(stop)].value_counts().head(20)
            if not common.empty:
                fig, ax = plt.subplots(figsize=(5, max(2, 0.18*len(common))))
                ax.axis('off')
                cell_text = [[w, int(c)] for w,c in zip(common.index, common.values)]
                tbl_fig = ax.table(cellText=cell_text, colLabels=['keyword','count'], loc='center')
                tbl_fig.auto_set_font_size(False); tbl_fig.set_fontsize(8); tbl_fig.scale(1,1.05)
                ax.set_title('Top defect keywords')
                buf = fig_to_png_buf(fig)
                images.append(('Top defect keywords', buf)); thumbs['keywords'] = buf

        if 'recommended_actions' in df.columns:
            try:
                lists = df['recommended_actions'].apply(lambda s: json.loads(s) if isinstance(s, str) else (s if isinstance(s, list) else []))
                all_actions = [a for sub in lists for a in sub]
                if all_actions:
                    rec_actions_counts = pd.Series(all_actions).value_counts().head(20)
            except Exception:
                rec_actions_counts = None
        if rec_actions_counts is not None:
            fig, ax = plt.subplots(figsize=(6,2.2))
            rec_actions_counts.plot(kind='bar', ax=ax)
            ax.set_title('Recommended actions (top)')
            buf = fig_to_png_buf(fig)
            images.append(('Recommended actions (top)', buf)); thumbs['rec_actions'] = buf

    except Exception:
        pass

    # summaries
    try:
        total_insp = len(df)
        if 'timestamp' in df.columns:
            min_ts = pd.to_datetime(df['timestamp']).min(); max_ts = pd.to_datetime(df['timestamp']).max()
            date_range_text = f"{min_ts.date()} to {max_ts.date()}"
        else:
            date_range_text = "n/a"
    except Exception:
        total_insp = len(df); date_range_text = 'n/a'

    try:
        if not words.empty:
            top_keywords_text = ", ".join([f"{w}({int(c)})" for w,c in zip(common.index[:6], common.values[:6])])
        else:
            top_keywords_text = "n/a"
    except Exception:
        top_keywords_text = "n/a"

    try:
        if isinstance(evals, pd.DataFrame) and not evals.empty:
            fails = evals[evals['eval_result']=='Fail']
            if not fails.empty:
                tf = fails['standard_id'].value_counts().head(6)
                top_fail_standards_text = ", ".join([f"{s}({int(c)})" for s,c in zip(tf.index, tf.values)])
            else:
                top_fail_standards_text = "n/a"
        else:
            top_fail_standards_text = "n/a"
    except Exception:
        top_fail_standards_text = "n/a"

    most_affected_components_text = "n/a"
    try:
        if not standards.empty:
            comp_keywords = standards[['component','keywords']].dropna()
            comp_map = {}
            for _, r in comp_keywords.iterrows():
                for k in str(r['keywords']).split(','):
                    kk = k.strip().lower()
                    if kk:
                        comp_map.setdefault(kk, []).append(r['component'])
            dd = ' '.join(df['defect_description'].fillna('').astype(str)).lower()
            counts = {}
            for k, comps in comp_map.items():
                if k and k in dd:
                    counts[tuple(comps)] = counts.get(tuple(comps), 0) + dd.count(k)
            if counts:
                top = sorted(counts.items(), key=lambda x: x[1], reverse=True)[:4]
                most_affected_components_text = ", ".join([f"{list(c[0])[0]}({int(cnt)})" for c,cnt in top])
    except Exception:
        pass

    # build PDF
    buffer = BytesIO()
    PAGE_WIDTH, PAGE_HEIGHT = A4
    doc = BaseDocTemplate(buffer, pagesize=A4,
                          leftMargin=16*mm, rightMargin=16*mm,
                          topMargin=34*mm, bottomMargin=18*mm)
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height - 12*mm, id='normal')

    logo_reader = None; logo_w = logo_h = 0
    if logo_bytes:
        try:
            logo_reader = ImageReader(BytesIO(logo_bytes)); logo_w, logo_h = logo_reader.getSize()
        except Exception:
            logo_reader = None

    styles = getSampleStyleSheet()
    style_title = ParagraphStyle('TitleCenter', parent=styles['Title'], alignment=TA_CENTER, spaceAfter=8, textColor=PRIMARY)
    style_section = ParagraphStyle('Section', parent=styles['Heading2'], alignment=TA_LEFT, spaceBefore=8, spaceAfter=6, textColor=SECONDARY)
    style_small = ParagraphStyle('Small', parent=styles['BodyText'], fontSize=9, spaceAfter=4, alignment=TA_LEFT)
    style_kpi = ParagraphStyle('KPI', parent=styles['Heading2'], alignment=TA_CENTER, textColor=KPI_TEXT, fontSize=12)

    def _header_footer(canvas, doc_obj):
        canvas.saveState()
        # top header band
        canvas.setFillColor(PRIMARY)
        canvas.rect(0, PAGE_HEIGHT - 28*mm, PAGE_WIDTH, 28*mm, stroke=0, fill=1)
        # logo if present
        if logo_reader:
            try:
                target_h = 18*mm
                aspect = logo_w / logo_h if logo_h else 1.0
                target_w = target_h * aspect
                canvas.drawImage(logo_reader, doc.leftMargin, PAGE_HEIGHT - 24*mm, width=target_w, height=target_h, preserveAspectRatio=True, mask='auto')
            except Exception:
                pass
        # title on header band (white)
        canvas.setFont('Helvetica-Bold', 14)
        canvas.setFillColor(colors.white)
        canvas.drawCentredString(PAGE_WIDTH/2, PAGE_HEIGHT - 18*mm, title)
        # footer
        canvas.setFont('Helvetica', 8)
        canvas.setFillColor(colors.grey)
        canvas.drawString(doc.leftMargin, 12*mm, "Generated by QC Report Generator")
        canvas.drawRightString(PAGE_WIDTH - doc.rightMargin, 12*mm, f"Page {doc_obj.page}")
        canvas.restoreState()

    doc.addPageTemplates([PageTemplate(id='withHeader', frames=[frame], onPage=_header_footer)])

    flowables = []
    # small top spacing to clear header band
    flowables.append(Spacer(1, 6))

    # Page 1: Findings
    flowables.append(Paragraph("Findings", style_section))
    flowables.append(Spacer(1,4))
    findings_rows = [
        [Paragraph('<b>Item</b>', style_small), Paragraph('<b>Description (1-2 lines)</b>', style_small), Paragraph('<b>Count / Example</b>', style_small)]
    ]
    findings_rows.append([Paragraph('Top defect keywords', style_small),
                          Paragraph('Most frequent keywords found in defect descriptions (quick indicator of root causes).', style_small),
                          Paragraph(top_keywords_text or 'n/a', style_small)])
    findings_rows.append([Paragraph('Top failing standards', style_small),
                          Paragraph('Standards triggered most frequently by inspections (automated matching).', style_small),
                          Paragraph(top_fail_standards_text or 'n/a', style_small)])
    findings_rows.append([Paragraph('Most affected components', style_small),
                          Paragraph('Components/assemblies mentioned most in defect descriptions.', style_small),
                          Paragraph(most_affected_components_text or 'n/a', style_small)])
    findings_rows.append([Paragraph('Total inspections', style_small),
                          Paragraph('Total inspection rows analyzed.', style_small),
                          Paragraph(str(total_insp), style_small)])
    findings_rows.append([Paragraph('Date range', style_small),
                          Paragraph('Timestamp range present in dataset.', style_small),
                          Paragraph(date_range_text or 'n/a', style_small)])

    findings_tbl = Table(findings_rows, colWidths=[doc.width*0.22, doc.width*0.56, doc.width*0.22], hAlign='LEFT',
                         style=[('VALIGN',(0,0),(-1,-1),'TOP'),
                                ('LEFTPADDING',(0,0),(-1,-1),6),
                                ('RIGHTPADDING',(0,0),(-1,-1),6),
                                ('BOTTOMPADDING',(0,0),(-1,-1),4),
                                ('TOPPADDING',(0,0),(-1,-1),4),
                                ('GRID',(0,0),(-1,-1),0.25,colors.lightgrey),
                                ('BACKGROUND',(0,0),(-1,0),TABLE_HEADER_BG)])
    flowables.append(findings_tbl)
    flowables.append(Spacer(1,6))
    findings_summary = f"In this dataset of {total_insp} inspections, the most frequent keywords are: {top_keywords_text or 'n/a'}. The top failing standards include {top_fail_standards_text or 'n/a'}."
    flowables.append(Paragraph(findings_summary, style_small))
    flowables.append(PageBreak())

    # Page 2: Compliance Status (full-width with colored header strip)
    flowables.append(Paragraph("Compliance Status", style_section))
    flowables.append(Spacer(1,6))
    comp_table_rows = [[Paragraph('<b>Compliance Level</b>', style_small), Paragraph('<b>Count</b>', style_small), Paragraph('<b>Percent</b>', style_small), Paragraph('<b>Short interpretation</b>', style_small)]]
    if not comp_ser.empty:
        tot = float(comp_ser.shape[0])
        for k,v in comp_ser.value_counts().items():
            pct = (v / tot)*100 if tot>0 else 0.0
            interp = "Immediate action" if str(k).lower().startswith('non') or 'fail' in str(k).lower() else ("Conditional review" if 'cond' in str(k).lower() else "Compliant")
            comp_table_rows.append([Paragraph(str(k), style_small), Paragraph(str(int(v)), style_small), Paragraph(f"{pct:.1f}%", style_small), Paragraph(interp, style_small)])
    else:
        comp_table_rows.append([Paragraph('n/a', style_small), Paragraph('0', style_small), Paragraph('0.0%', style_small), Paragraph('No compliance field', style_small)])

    comp_table = Table(comp_table_rows,
                       colWidths=[doc.width*0.20, doc.width*0.12, doc.width*0.12, doc.width*0.56],
                       style=[('VALIGN',(0,0),(-1,-1),'TOP'),
                              ('LEFTPADDING',(0,0),(-1,-1),6),
                              ('RIGHTPADDING',(0,0),(-1,-1),6),
                              ('BOTTOMPADDING',(0,0),(-1,-1),4),
                              ('TOPPADDING',(0,0),(-1,-1),4),
                              ('GRID',(0,0),(-1,-1),0.25,colors.lightgrey),
                              ('BACKGROUND',(0,0),(-1,0),TABLE_HEADER_BG)])
    flowables.append(comp_table)
    flowables.append(Spacer(1,6))

    try:
        if not comp_ser.empty:
            comp_mode = comp_ser.value_counts().idxmax()
            comp_summary_text = f"Most inspections were <b>{comp_mode}</b>. Distribution: " + ", ".join([f"{k}: {v}" for k,v in comp_ser.value_counts().items()]) + "."
        else:
            comp_summary_text = "No compliance data available."
    except Exception:
        comp_summary_text = "Compliance summary could not be computed."
    flowables.append(Paragraph(comp_summary_text, style_small))
    flowables.append(PageBreak())

    # Page 3: Recommended Actions
    flowables.append(Paragraph("Recommended Actions Summary", style_section))
    flowables.append(Spacer(1,6))
    rec_rows = [[Paragraph('<b>Recommended Action</b>', style_small), Paragraph('<b>Count</b>', style_small), Paragraph('<b>Short guidance</b>', style_small)]]
    if rec_actions_counts is not None and not rec_actions_counts.empty:
        for act,cnt in rec_actions_counts.items():
            guidance = "Contain & inspect" if 'contain' in act.lower() or 'hold' in act.lower() else ("Repair/replace" if 'repair' in act.lower() else "Investigate further")
            rec_rows.append([Paragraph(str(act), style_small), Paragraph(str(int(cnt)), style_small), Paragraph(guidance, style_small)])
    else:
        rec_rows.append([Paragraph('No aggregated actions', style_small), Paragraph('0', style_small), Paragraph('No actions found', style_small)])

    rec_table = Table(rec_rows,
                      colWidths=[doc.width*0.50, doc.width*0.12, doc.width*0.38],
                      style=[('VALIGN',(0,0),(-1,-1),'TOP'),
                             ('LEFTPADDING',(0,0),(-1,-1),6),
                             ('RIGHTPADDING',(0,0),(-1,-1),6),
                             ('BOTTOMPADDING',(0,0),(-1,-1),4),
                             ('TOPPADDING',(0,0),(-1,-1),4),
                             ('GRID',(0,0),(-1,-1),0.25,colors.lightgrey),
                             ('BACKGROUND',(0,0),(-1,0),TABLE_HEADER_BG)])
    flowables.append(rec_table)
    flowables.append(Spacer(1,6))
    if rec_actions_counts is not None and not rec_actions_counts.empty:
        top5 = ", ".join([f"{a}({int(c)})" for a,c in rec_actions_counts.head(5).items()])
        rec_summary_text = "Most common corrective actions detected were: " + top5 + "."
    else:
        rec_summary_text = "No aggregated recommended actions found in dataset."
    flowables.append(Paragraph(rec_summary_text, style_small))
    flowables.append(PageBreak())

    # Subsequent pages: compact chart grid (2 columns)
    cell_w = (doc.width - 8) / 2.0
    row_cells = []
    for caption, buf in images:
        try:
            try:
                rd = ImageReader(buf); iw, ih = rd.getSize(); aspect = (ih/iw) if iw and ih else 0.6
            except Exception:
                aspect = 0.6
            max_cell_h = doc.height * 0.55
            target_w = cell_w; target_h = target_w * aspect
            if target_h > max_cell_h:
                scale = max_cell_h / target_h; target_w *= scale; target_h = max_cell_h
            caption_p = Paragraph(f"<b>{caption}</b>", style_small)
            img_flow = Image(buf, width=target_w, height=target_h)
            row_cells.append([caption_p, img_flow])
        except Exception:
            row_cells.append([Paragraph(caption + " (failed)", style_small), Paragraph("", style_small)])

        if len(row_cells) == 2:
            left = row_cells[0]; right = row_cells[1]
            left_stack = [left[0], left[1]]; right_stack = [right[0], right[1]]
            t = Table([[left_stack, right_stack]], colWidths=[cell_w, cell_w], style=[('VALIGN',(0,0),(-1,-1),'TOP')])
            flowables.append(t); flowables.append(Spacer(1,4))
            row_cells = []

    if len(row_cells) == 1:
        left = row_cells[0]; left_stack = [left[0], left[1]]
        t = Table([[left_stack, Paragraph("", style_small)]], colWidths=[cell_w, cell_w])
        flowables.append(t); flowables.append(Spacer(1,4))

    # Final: top failing standards list
    if isinstance(evals, pd.DataFrame) and not evals.empty:
        try:
            fails = evals[evals['eval_result']=='Fail']
            top_fail_stds = fails['standard_id'].value_counts().head(200)
            if not top_fail_stds.empty:
                flowables.append(PageBreak()); flowables.append(Paragraph("Top failing standards (full list)", style_section))
                table_data = [[Paragraph('<b>standard_id</b>', style_small), Paragraph('<b>fail_count</b>', style_small)]]
                for s,cnt in zip(top_fail_stds.index, top_fail_stds.values):
                    table_data.append([Paragraph(str(s), style_small), Paragraph(str(int(cnt)), style_small)])
                t = Table(table_data, colWidths=[doc.width*0.6, doc.width*0.2],
                          style=[('VALIGN',(0,0),(-1,-1),'TOP'), ('GRID',(0,0),(-1,-1),0.25,colors.lightgrey)])
                flowables.append(t)
        except Exception:
            pass

    # build
    try:
        doc.build(flowables)
    except Exception as e:
        fallback = []
        fallback.append(Paragraph(title, style_section)); fallback.append(Spacer(1,6))
        fallback.append(Paragraph(f"Total inspections: <b>{total_insp}</b>", style_small))
        fallback.append(Paragraph("PDF generation encountered issues embedding charts/tables; see server logs.", style_small))
        try:
            doc.build(fallback)
        except Exception:
            raise RuntimeError("PDF build failed completely: " + str(e))

    buffer.seek(0)
    return buffer.read()

# -------------------------
# Streamlit UI
# -------------------------
st.set_page_config(page_title='QC Report Generator (Full)', layout='wide')
st.title('Manufacturing Quality Control — Report Generator')

with st.sidebar:
    st.header('Options')
    use_synthetic = st.checkbox('Use synthetic vehicle inspection sample data', value=True)
    n_samples = st.slider('Synthetic samples', min_value=50, max_value=2000, value=200, step=50)
    train_model = st.button('Train / Retrain Models')
    uploaded = st.file_uploader('Or upload inspection CSV', type=['csv'])
    st.markdown('---')
    st.subheader('Standards')
    st.write('Using built-in company standards (Option A). You may upload your own standards CSV/JSON.')
    uploaded_standards = st.file_uploader('Upload standards (CSV or JSON)', type=['csv','json'])
    st.markdown('---')
    st.subheader('DeepSeek (optional)')
    st.write('API key should be set in Streamlit secrets or env var DEEPSEEK_API_KEY.')
    ds_api = st.text_input('DeepSeek API key (optional - paste for one-off use)', type='password')
    ds_endpoint = st.text_input('DeepSeek endpoint (optional)', value='')
    st.markdown('---')
    st.subheader('PDF / Branding')
    logo_file = st.file_uploader("Upload logo (PNG/JPG) for PDF header (optional)", type=["png","jpg","jpeg"])
    logo_bytes = logo_file.read() if logo_file is not None else None

# Load/generate data
if use_synthetic and uploaded is None:
    def generate_vehicle_inspections_small(n=200, seed=42):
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
                'inspection_id': f'VEH-INSP-{base + i}',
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
    df = generate_vehicle_inspections_small(n=n_samples)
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

# Generate reports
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
    for i, (k, md) in enumerate(reports.items()):
        if i > 199: break
        with st.expander(f"{k}", expanded=(i < 6)):
            st.markdown(f'**{k}** — Preview')
            st.code(md, language='markdown')
            col_a, col_b, col_c = st.columns([1,1,1])
            col_a.download_button(label=f"Download {k}.md", data=md, file_name=f"{k}.md")
            try:
                pdf_bytes = render_markdown_to_pdf_bytes(md, title=k)
                col_b.download_button(label=f"Download {k}.pdf", data=pdf_bytes, file_name=f"{k}.pdf", mime='application/pdf')
            except Exception as e:
                col_b.warning(f"PDF export unavailable: {e}")
            col_c.button(f'Inspect {k} (open preview)')

    zip_md = reports_to_zip(reports)
    st.download_button('Download all reports (.zip of .md)', data=zip_md, file_name='qc_reports_md.zip')

    if st.button('Generate and Download all reports as PDFs (.zip)'):
        with st.spinner('Rendering PDFs...'):
            try:
                zip_pdfs = reports_pdfs_to_zip(reports)
                st.download_button('Download all reports as PDFs (.zip)', data=zip_pdfs, file_name='qc_reports_pdfs.zip')
            except Exception as e:
                st.error(f'Failed to render PDFs: {e}')

st.markdown('---')

# Standards Compliance Dashboard (filters + charts)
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
            min_ts = df['timestamp_dt'].min(); max_ts = df['timestamp_dt'].max()
            start_dt, end_dt = st.date_input('Date range', value=[min_ts.date(), max_ts.date()])
        except Exception:
            start_dt, end_dt = None, None
    else:
        start_dt, end_dt = None, None

with col2:
    st.subheader('Overview')
    if df.empty:
        st.info('No inspection data to show in dashboard.')
    else:
        evals = compute_standard_evaluations(df, standards)
        filt = pd.Series(True, index=evals.index)
        if selected_category != 'All':
            filt &= evals['standard_category'] == selected_category
        if selected_severity != 'All':
            filt &= evals['standard_severity'] == selected_severity
        if start_dt and end_dt:
            try:
                start_ts = pd.Timestamp(start_dt); end_ts = pd.Timestamp(end_dt) + pd.Timedelta(days=1)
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
        ax1.set_title('Standards Evaluation Distribution'); ax1.set_ylabel('Count')
        st.pyplot(fig1)

        fails = subset[subset['eval_result']=='Fail']
        if not fails.empty:
            sev_counts = fails['standard_severity'].value_counts()
            fig2, ax2 = plt.subplots(figsize=(6,3))
            sev_counts.plot(kind='bar', ax=ax2)
            ax2.set_title('Failures by Standard Severity'); ax2.set_ylabel('Fail Count')
            st.pyplot(fig2)
        else:
            st.info('No Fail records in current filter.')

        top_fail_stds = fails['standard_id'].value_counts().head(10)
        if not top_fail_stds.empty:
            st.subheader('Top failing standards'); st.table(top_fail_stds.rename_axis('standard_id').reset_index(name='fail_count'))

        try:
            subset['timestamp_dt'] = pd.to_datetime(subset['timestamp'])
            timeseries = subset[subset['eval_result']=='Fail'].groupby(subset['timestamp_dt'].dt.date).size()
            if not timeseries.empty:
                fig3, ax3 = plt.subplots(figsize=(8,3)); timeseries.plot(ax=ax3)
                ax3.set_title('Daily Failures (by date)'); ax3.set_ylabel('Fail Count'); ax3.set_xlabel('Date')
                st.pyplot(fig3)
        except Exception:
            pass

# Overall summary & PDF
st.header('Manufacturing Quality Control Report Generator')
if df.empty:
    st.info('No inspection data yet.')
else:
    if 'compliance' in df.columns:
        comp_counts = df['compliance'].value_counts()
        st.subheader('Dataset Compliance Summary')
        fig4, ax4 = plt.subplots(figsize=(6,3)); comp_counts.plot(kind='bar', ax=ax4)
        ax4.set_title('Inspection Compliance (reported)'); ax4.set_ylabel('Count'); st.pyplot(fig4)

    st.subheader('Inspections by Product Line')
    by_line = df.groupby(df['product_line'].fillna(df.get('vehicle_model','Unknown'))).size().sort_values(ascending=False)
    fig5, ax5 = plt.subplots(figsize=(8,3)); by_line.plot(kind='bar', ax=ax5)
    ax5.set_ylabel('Inspection Count'); st.pyplot(fig5)

    st.subheader('Top Defect Keywords')
    words = pd.Series(' '.join(df['defect_description'].fillna('').astype(str)).lower().split())
    common = words[~words.isin(['the','and','at','in','on','of','a','an'])].value_counts().head(20)
    st.table(common.rename_axis('word').reset_index(name='count'))

    try:
        evals = compute_standard_evaluations(df, standards)
    except Exception:
        evals = pd.DataFrame()

    # Simple overall summary PDF
    try:
        summary_pdf = render_overall_summary_pdf_advanced(df, evals, standards, title='Manufacturing Quality Control Report Generator', logo_bytes=logo_bytes)
        st.download_button('Download Advanced Overall Summary (PDF)', data=summary_pdf, file_name='qc_overall_summary_advanced.pdf', mime='application/pdf')
    except Exception as e:
        st.error(f'Failed to render advanced overall summary PDF: {e}')

st.markdown('---')

# End of file
