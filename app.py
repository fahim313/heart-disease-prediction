# ZeroGPU: "spaces" must be imported first
try:
    import spaces  # pyright: ignore[reportMissingImports]
except ImportError:  # not installed on a local machine
    spaces = None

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

EMPTY_RESULT = """
<div class="sheet empty">
  <h3>Report is waiting</h3>
  <p>Enter all 13 values and select <b>Assess risk</b>.</p>
</div>
"""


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
    for name, value in items[:8]:
        side = "up" if value > 0 else "down"
        width = abs(value) / largest * 50
        rows += (
            f'<div class="row"><span>{LABELS.get(name, name)}</span>'
            f'<div class="axis"><i class="{side}" style="width:{width:.1f}%"></i></div>'
            f'<em>{value:+.2f}</em></div>'
        )
    return rows


def predict(*values):
    if any(v is None for v in values):
        raise gr.Error("Fill in all 13 values before assessing.")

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
      <div class="ends"><span>0%</span><span>50%</span><span>100%</span></div>
      <h4>What moved this result</h4>
      <div class="ends"><span>Lowers risk</span><span>Raises risk</span></div>
      {factor_rows(items)}
    </div>
    """


# ---------------- UI ----------------

CSS = """
gradio-app { background: #f4f6f7 !important; }
.gradio-container, .dark .gradio-container {
    --body-background-fill: #f4f6f7;
    --body-text-color: #16232e;
    --body-text-color-subdued: #4d5a66;
    --block-background-fill: #ffffff;
    --block-border-color: #d9dee3;
    --block-label-background-fill: #ffffff;
    --block-label-text-color: #16232e;
    --block-title-text-color: #16232e;
    --block-info-text-color: #4d5a66;
    --border-color-primary: #d9dee3;
    --input-background-fill: #f8fafb;
    --checkbox-label-background-fill: #f8fafb;
    --checkbox-label-background-fill-selected: #fbe4e7;
    --checkbox-label-text-color: #16232e;
    --checkbox-label-text-color-selected: #c8102e;
    --button-primary-background-fill: #c8102e;
    --button-primary-background-fill-hover: #9f0c24;
    --button-primary-text-color: #ffffff;
    max-width: 1140px !important;
    margin: 0 auto !important;
    color: #16232e;
}
#top { background-color: #fff; border: 1px solid #eccfd3; border-radius: 4px;
       padding: 26px 30px 8px;
       background-image: linear-gradient(#f6dfe2 1px, transparent 1px),
                         linear-gradient(90deg, #f6dfe2 1px, transparent 1px);
       background-size: 18px 18px; }
#top h1 { margin: 0; font-size: 38px; color: #16232e;
          font-family: "Barlow Semi Condensed", sans-serif; }
#top p { margin: 4px 0 0; color: #4d5a66; }
#top svg { width: 100%; height: 64px; display: block; }
#top path { fill: none; stroke: #c8102e; stroke-width: 2;
            vector-effect: non-scaling-stroke; }
.group { border-top: 3px solid #16232e !important; border-radius: 4px !important; }
.group h3 { margin: 8px 12px; color: #16232e; }

.sheet { background: #fff; border: 1px solid #d9dee3; border-radius: 4px;
         border-top: 10px solid #16232e; padding: 24px;
         box-shadow: 8px 8px 0 #f1d9dc; }
.sheet.high { border-top-color: #c8102e; }
.sheet.low  { border-top-color: #1f6f8b; }
.sheet h2, .sheet h3, .sheet h4, .sheet p, .sheet span,
.sheet em, .sheet div, .sheet small { color: #16232e; }
.sheet.empty { text-align: center; padding: 100px 24px; }
.sheet h2 { margin: 0; font-size: 24px; }
.score { font: 700 80px/1.1 "Barlow Semi Condensed", sans-serif; }
.score small { font-size: 32px; }
.scale { position: relative; height: 10px; margin: 18px 6px 6px;
         background: linear-gradient(90deg, #1f6f8b, #e9e4d8, #c8102e); }
.scale i { position: absolute; top: -6px; width: 4px; height: 22px;
           margin-left: -2px; background: #16232e; }
.ends { display: flex; justify-content: space-between; font-size: 12px; }
.sheet h4 { margin: 26px 0 8px; padding-top: 16px; border-top: 1px dashed #b8c0c8; }
.row { display: grid; grid-template-columns: 42% 1fr 46px; gap: 8px;
       align-items: center; padding: 5px 0; font-size: 14px; }
.row em { font-style: normal; text-align: right; }
.axis { position: relative; height: 12px;
        background: linear-gradient(#16232e, #16232e) center / 1px 100% no-repeat; }
.axis i { position: absolute; top: 0; height: 12px; }
.axis i.up { left: 50%; background: #c8102e; }
.axis i.down { right: 50%; background: #1f6f8b; }
footer { display: none !important; }
"""

FONT = ('<link rel="stylesheet" href="https://fonts.googleapis.com/css2?'
        'family=Barlow+Semi+Condensed:wght@600;700&display=swap">')

TRACE = ('<svg viewBox="0 0 800 60" preserveAspectRatio="none" aria-hidden="true">'
         '<path d="M0 36H90l12-8 12 8h30l8 10 12-42 12 50 8-18h40l18-14 20 14'
         'H390l12-8 12 8h30l8 10 12-42 12 50 8-18h40l18-14 20 14H800"/></svg>')

STYLE = {
    "theme": Base(primary_hue="red", neutral_hue="slate",
                  font=[GoogleFont("Atkinson Hyperlegible"), "sans-serif"]),
    "css": CSS,
}
IS_GRADIO_6 = int(gr.__version__.split(".")[0]) >= 6
YES_NO = [("No", 0), ("Yes", 1)]


def number(label, info=None):
    return gr.Number(label=label, info=info, value=None)


with gr.Blocks(title="Heart Disease Risk Assessment",
               **({} if IS_GRADIO_6 else STYLE)) as app:

    gr.HTML(FONT + '<div id="top"><h1>Heart Disease Risk Assessment</h1>'
            '<p>Risk estimate with the reasons behind it. Not a medical diagnosis.</p>'
            + TRACE + '</div>')

    with gr.Row():
        with gr.Column(scale=3):
            with gr.Group(elem_classes="group"):
                gr.Markdown("### Patient and symptoms")
                with gr.Row():
                    age = number("Age", "Years")
                    sex = gr.Radio([("Female", 0), ("Male", 1)], label="Sex", value=None)
                with gr.Row():
                    cp = number("Chest pain type", "Dataset code")
                    exang = gr.Radio(YES_NO, label="Exercise angina", value=None)

            with gr.Group(elem_classes="group"):
                gr.Markdown("### Vitals and blood")
                with gr.Row():
                    trestbps = number("Resting BP", "mm Hg")
                    chol = number("Cholesterol", "mg/dl")
                with gr.Row():
                    thalach = number("Max heart rate", "bpm")
                    fbs = gr.Radio(YES_NO, label="Fasting sugar above 120 mg/dl", value=None)

            with gr.Group(elem_classes="group"):
                gr.Markdown("### Cardiac tests")
                with gr.Row():
                    restecg = number("Resting ECG", "Dataset code")
                    oldpeak = number("Oldpeak", "ST depression")
                    slope = number("Slope", "Dataset code")
                with gr.Row():
                    ca = number("Major vessels (ca)", "Count")
                    thal = number("Thal", "Dataset code")

            btn = gr.Button("Assess risk", variant="primary")

        with gr.Column(scale=2):
            report = gr.HTML(EMPTY_RESULT)

    btn.click(
        predict,
        inputs=[age, sex, cp, trestbps, chol, fbs, restecg,
                thalach, exang, oldpeak, slope, ca, thal],
        outputs=report,
    )


if __name__ == "__main__":
    app.launch(ssr_mode=False, **(STYLE if IS_GRADIO_6 else {}))