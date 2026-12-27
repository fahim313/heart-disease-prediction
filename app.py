# ZeroGPU: "spaces" must be imported first
try:
    import spaces  # pyright: ignore[reportMissingImports]
except ImportError:  # not installed on a local machine
    spaces = None

import os

os.environ["GRADIO_SSR_MODE"] = "False"  # must be set before the UI launches

import gradio as gr
import joblib
import numpy as np
import pandas as pd
import shap  # noqa: F401  (needed to load the saved explainer)
from gradio.themes import Base, GoogleFont

model = joblib.load("best_model.pkl")
feature_info = joblib.load("feature_info.pkl")
explainer = joblib.load("shap_explainer.pkl")

all_features = feature_info["numeric_features"] + feature_info["categorical_features"]

# Same order as the inputs in the UI
INPUT_NAMES = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
               "thalach", "exang", "oldpeak", "slope", "ca", "thal"]

LABELS = {
    "age": "Age", "sex": "Sex", "cp": "Chest pain type",
    "trestbps": "Resting blood pressure", "chol": "Cholesterol",
    "fbs": "Fasting blood sugar", "restecg": "Resting ECG",
    "thalach": "Max heart rate", "exang": "Exercise angina",
    "oldpeak": "ST depression", "slope": "ST slope",
    "ca": "Major vessels", "thal": "Thalassemia",
}

if spaces is not None:
    @spaces.GPU
    def _zerogpu_placeholder():  # ZeroGPU needs one; never called
        pass


# ---------------- Logic ----------------

# Human (anatomical) heart: great vessels, ventricles and coronary arteries
HEART = (
    '<svg class="heart" viewBox="0 0 64 64" aria-hidden="true">'
    '<path class="tube" stroke-width="8" d="M21 8V32M31 30V18C31 9 45 9 45 18V27"/>'
    '<path class="tube" stroke-width="3.5" d="M34 13L32 4M39 12V3M43 13L46 5"/>'
    '<path class="tube" stroke-width="7" d="M32 33C35 24 43 21 55 22"/>'
    '<path d="M19 26C12 30 10 39 15 47C21 55 33 60 45 61C52 57 56 49 54 39'
    'C53 30 47 25 39 25C32 22 24 23 19 26Z"/>'
    '<path class="vein" d="M31 28C28 37 36 45 43 57M33 40L43 40M29 34L20 43M38 49L47 47"/>'
    '</svg>'
)

EMPTY_RESULT = ('<div class="sheet empty">' + HEART + '<h3>Ready to assess</h3>'
                '<p>Fill in the form and select <b>Assess risk</b>.</p></div>')


def shap_by_feature(X):
    values = explainer.shap_values(X)
    if isinstance(values, list):
        values = values[1]
    values = np.asarray(values)
    if values.ndim == 3:          # (rows, columns, classes)
        values = values[:, :, 1]
    values = values[0]

    # One-hot encoded columns are added back to their original feature
    try:
        columns = model.named_steps["preprocessor"].get_feature_names_out()
    except AttributeError:
        columns = all_features
    if len(columns) != len(values):
        raise gr.Error("SHAP columns do not match the model's features.")

    totals = dict.fromkeys(all_features, 0.0)
    for column, value in zip(columns, values):
        name = str(column).split("__")[-1]
        for feature in all_features:
            if name == feature or name.startswith(feature + "_"):
                totals[feature] += float(value)
                break
    return sorted(totals.items(), key=lambda x: abs(x[1]), reverse=True)


def factor_rows(items):
    largest = max(abs(v) for _, v in items) or 1
    rows = ""
    for name, value in items[:6]:
        side = "up" if value > 0 else "down"
        width = abs(value) / largest * 50
        rows += (
            f'<div class="factor"><span>{LABELS.get(name, name)}</span>'
            f'<div class="axis"><i class="{side}" style="width:{width:.1f}%"></i></div>'
            f'<em>{value:+.2f}</em></div>'
        )
    return rows


def predict(*values):
    if any(v is None for v in values):
        raise gr.Error("Please complete all fields before assessing the risk.")

    record = dict(zip(INPUT_NAMES, values))
    # Columns are matched by name, not by position
    data = pd.DataFrame([record])[all_features]

    pred = model.predict(data)[0]
    prob = float(model.predict_proba(data)[0][1]) * 100
    items = shap_by_feature(model.named_steps["preprocessor"].transform(data))

    tone = "high" if pred == 1 else "low"
    title = "Higher risk indicated" if pred == 1 else "Lower risk indicated"

    return f"""
    <div class="sheet {tone}">
      <h2>{title}</h2>
      <div class="score">{prob:.1f}<small>%</small></div>
      <p>Model probability of heart disease</p>
      <div class="scale"><i style="left:{prob:.1f}%"></i></div>
      <h4>Main factors</h4>
      <div class="ends"><span>Lowers risk</span><span>Raises risk</span></div>
      {factor_rows(items)}
    </div>
    """


# ---------------- UI ----------------

CSS = """
gradio-app, body { background: #f6eef0 !important; }
.gradio-container, .dark .gradio-container, .dark {
    --body-background-fill: #f6eef0; --background-fill-primary: #ffffff;
    --background-fill-secondary: #fbf7f8; --body-text-color: #2a1219;
    --body-text-color-subdued: #7a5c64; --block-background-fill: transparent;
    --block-border-width: 0px; --block-shadow: none;
    --block-label-background-fill: transparent; --block-label-text-color: #2a1219;
    --block-title-text-color: #2a1219; --block-title-text-weight: 600;
    --block-title-text-size: 13px; --border-color-primary: #e6d3d8;
    --input-background-fill: #fbf7f8; --input-border-width: 1px;
    --input-border-color: #e6d3d8; --input-radius: 8px; --input-padding: 7px 10px;
    --checkbox-label-background-fill: #fbf7f8;
    --checkbox-label-background-fill-selected: #b3123b;
    --checkbox-label-text-color: #2a1219;
    --checkbox-label-text-color-selected: #ffffff;
    --checkbox-label-padding: 6px 10px;
    --button-primary-background-fill: #b3123b;
    --button-primary-background-fill-hover: #8d0c2d;
    --button-primary-text-color: #ffffff;
    --button-secondary-background-fill: #fbf7f8;
    --button-secondary-text-color: #2a1219;
    color: #2a1219;
}
.gradio-container { max-width: 1280px !important; margin: 0 auto !important;
                    padding: 12px !important; }
#top { display: flex; align-items: center; gap: 14px; padding: 12px 20px;
       border-radius: 14px; background: linear-gradient(110deg, #4a0618, #b3123b); }
#top h1 { margin: 0; font-size: 22px; color: #fff; }
#top p { margin: 0; font-size: 12px; color: #ffd9e0; }
#top .heart { width: 50px; height: 50px; color: #fff; flex: none; }
.heart { fill: currentColor; }
.heart .tube, .heart .vein { fill: none; stroke: currentColor; stroke-linecap: round; }
.heart .vein { stroke: #b3123b; stroke-width: 2; }
#top .ecg { flex: 1; min-width: 0; height: 44px; }
.ecg path { fill: none; stroke: #ff9db0; stroke-width: 2; stroke-dasharray: 1000;
            vector-effect: non-scaling-stroke; animation: trace 3s linear infinite; }
.heart { animation: beat 1.2s ease-in-out infinite; }
@keyframes beat { 0%, 40%, 100% { transform: scale(1); } 20% { transform: scale(1.15); } }
@keyframes trace { from { stroke-dashoffset: 1000; } to { stroke-dashoffset: 0; } }
@media (prefers-reduced-motion: reduce) { .heart, .ecg path { animation: none; } }

#main { flex-wrap: nowrap !important; align-items: stretch; gap: 12px !important; }
#form, .sheet { background: #fff; border: 1px solid #e6d3d8; border-radius: 14px; }
#form { padding: 14px !important; min-width: 0 !important; }
#fields { display: grid !important; gap: 8px 14px !important;
          grid-template-columns: repeat(3, minmax(0, 1fr)); }
#fields .form { display: contents !important; }
#fields .block { padding: 0 !important; min-width: 0 !important; }
#side { min-width: 0 !important; }

#actions { display: flex !important; flex-wrap: nowrap !important;
           gap: 12px !important; margin-top: 10px; }
#actions button { min-height: 44px; border-radius: 8px !important;
                  border: 1px solid #e6d3d8 !important; }

.sheet { padding: 16px; height: 100%; box-sizing: border-box; }
.sheet.high { border-top: 6px solid #b3123b; }
.sheet.low { border-top: 6px solid #13795b; }
.sheet h2, .sheet h3, .sheet h4, .sheet p, .sheet span,
.sheet em, .sheet div, .sheet small, .sheet b { color: #2a1219; }
.sheet.empty { display: flex; flex-direction: column; align-items: center;
               justify-content: center; text-align: center; }
.sheet.empty .heart { width: 110px; height: 110px; color: #b3123b; }
.sheet.empty .heart .vein { stroke: #fff; }
.sheet h2 { margin: 0; font-size: 18px; }
.sheet p { margin: 0; font-size: 13px; }
.score { font-size: 46px; font-weight: 700; line-height: 1.2; }
.score small { font-size: 22px; }
.scale { position: relative; height: 8px; margin: 8px 4px; border-radius: 4px;
         background: linear-gradient(90deg, #13795b, #e0a93b, #b3123b); }
.scale i { position: absolute; top: -5px; width: 4px; height: 18px;
           margin-left: -2px; background: #2a1219; }
.sheet h4 { margin: 10px 0 2px; }
.ends { display: flex; justify-content: space-between; font-size: 11px; }
.factor { display: grid; grid-template-columns: 46% 1fr 40px; gap: 6px;
          align-items: center; padding: 3px 0; font-size: 12px; }
.factor em { font-style: normal; text-align: right; }
.axis { position: relative; height: 8px;
        background: linear-gradient(#7a5c64, #7a5c64) center / 1px 100% no-repeat; }
.axis i { position: absolute; top: 0; height: 8px; }
.axis i.up { left: 50%; background: #b3123b; }
.axis i.down { right: 50%; background: #13795b; }
footer { display: none !important; }

/* Tablet and small laptop: report moves below the form */
@media (max-width: 960px) {
    #main { flex-wrap: wrap !important; }
    #form, #side { flex: 1 1 100% !important; width: 100%; }
    .sheet { height: auto; }
    .sheet.empty { padding: 28px 16px; }
}
/* Phone: two fields per row, buttons stacked */
@media (max-width: 760px) {
    #fields { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    #fields input { font-size: 16px !important; }
    #top .ecg { display: none; }
    #actions { flex-direction: column-reverse !important; }
    #actions button { width: 100% !important; flex: none !important; }
}
/* Small phone: one field per row */
@media (max-width: 420px) {
    .gradio-container { padding: 8px !important; }
    #top { padding: 10px 12px; gap: 10px; }
    #top h1 { font-size: 18px; }
    #top .heart { width: 38px; height: 38px; }
    #form { padding: 10px !important; }
    #fields { grid-template-columns: minmax(0, 1fr); }
}
"""

STYLE = {
    "theme": Base(primary_hue="red", neutral_hue="slate",
                  font=[GoogleFont("Manrope"), "sans-serif"]),
    "css": CSS,
}
IS_GRADIO_6 = int(gr.__version__.split(".")[0]) >= 6
YES_NO = [("No", 0), ("Yes", 1)]


def number(name, label, low=None, high=None):
    return gr.Number(label=label, value=None,
                     minimum=low, maximum=high)


def coded(name):
    """Dropdown of the exact codes the model was trained on, if available."""
    try:
        for kind, step, cols in model.named_steps["preprocessor"].transformers_:
            if kind == "remainder":
                continue
            cols = list(cols)
            if name in cols:
                encoder = step.steps[-1][1] if hasattr(step, "steps") else step
                codes = encoder.categories_[cols.index(name)]
                codes = [c.item() if hasattr(c, "item") else c for c in codes]
                return gr.Dropdown([(str(c), c) for c in codes], value=None,
                                   label=LABELS[name])
    except (AttributeError, KeyError, IndexError, TypeError, ValueError):
        pass
    return number(name, LABELS[name])


with gr.Blocks(title="Heart Disease Risk Assessment",
               **({} if IS_GRADIO_6 else STYLE)) as demo:

    gr.HTML('<div id="top">' + HEART +
            '<div><h1>Heart Disease Risk Assessment</h1>'
            '<p>Risk estimate with the reasons behind it. Not a medical diagnosis.</p></div>'
            '<svg class="ecg" viewBox="0 0 400 60" preserveAspectRatio="none" aria-hidden="true">'
            '<path d="M0 34H70l10-8 10 8h25l8 10 12-40 12 48 8-18h50l15-12 17 12h50'
            'l8 10 12-40 12 48 8-18h73"/></svg></div>')

    with gr.Row(elem_id="main"):
        with gr.Column(scale=3, elem_id="form"):
            with gr.Column(elem_id="fields"):
                age = number("age", "Age (years)", 1, 120)
                sex = gr.Radio([("Female", 0), ("Male", 1)], label="Sex", value=None)
                cp = coded("cp")
                trestbps = number("trestbps", "Resting BP (mm Hg)", 50, 260)
                chol = number("chol", "Cholesterol (mg/dl)", 80, 700)
                fbs = gr.Radio(YES_NO, label="Sugar above 120 mg/dl", value=None)
                restecg = coded("restecg")
                thalach = number("thalach", "Max heart rate (bpm)", 50, 250)
                exang = gr.Radio(YES_NO, label=LABELS["exang"], value=None)
                oldpeak = number("oldpeak", "ST depression (oldpeak)")
                slope = coded("slope")
                ca = coded("ca")
                thal = coded("thal")

            with gr.Row(elem_id="actions"):
                clear = gr.Button("Clear form", variant="secondary", scale=1, min_width=100)
                btn = gr.Button("Assess risk", variant="primary", scale=3)

        with gr.Column(scale=2, elem_id="side"):
            report = gr.HTML(EMPTY_RESULT)

    inputs = [age, sex, cp, trestbps, chol, fbs, restecg,
              thalach, exang, oldpeak, slope, ca, thal]

    btn.click(predict, inputs=inputs, outputs=report).success(
        None,
        js="() => { if (window.innerWidth <= 960) document.querySelector('.sheet')"
           "?.scrollIntoView({behavior: 'smooth'}); }",
    )
    clear.click(lambda: [None] * len(inputs) + [EMPTY_RESULT],
                outputs=inputs + [report])


if __name__ == "__main__":
    on_render = "RENDER" in os.environ  # Render sets this variable itself
    demo.launch(
        server_name="0.0.0.0" if on_render else "127.0.0.1",
        server_port=int(os.environ.get("PORT", "7860")),
        ssr_mode=False,
        **(STYLE if IS_GRADIO_6 else {}),
    )