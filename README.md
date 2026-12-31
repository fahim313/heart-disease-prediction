# CardioInsight – Explainable Heart Disease Risk Prediction

A machine learning web application that estimates the likelihood of heart disease from 13 health measurements. It uses a Random Forest classifier and SHAP (SHapley Additive exPlanations) to show which factors influenced each prediction.

**Live demo:** [heart-disease-predictor-dpax.onrender.com](https://heart-disease-predictor-dpax.onrender.com)

> The demo runs on Render's free plan, so the first visit after a period of inactivity may take a minute or so to load.

## Features

- **Risk estimate:** Shows the model's probability of heart disease with a higher or lower risk result.
- **Explainable predictions:** Displays the six most influential factors and whether each raises or lowers the risk.
- **Responsive interface:** Adapts to desktop, tablet and mobile screens.
- **Input validation:** Asks the user to complete all fields and limits values such as age and blood pressure to set ranges.

## Model

Random Forest, Logistic Regression, K-Nearest Neighbors and Support Vector Machine were evaluated. Random Forest was selected as the final model.

| Metric | Score |
|---|---:|
| Accuracy | 91.30% |

## Dataset

[Heart Disease Cleveland Dataset (Kaggle)](https://www.kaggle.com/datasets/ritwikb3/heart-disease-cleveland)

The full data analysis, preprocessing, training and evaluation are in the [Google Colab notebook](https://colab.research.google.com/drive/1yNciS9wZeU4zBjzW4jHMqkyJlF9WbSaH?usp=sharing).

## Technology Stack

| Category | Technology |
|---|---|
| Language | Python 3.13 |
| Machine learning | scikit-learn |
| Explainability | SHAP |
| Data processing | pandas, NumPy |
| Web interface | Gradio 6 |
| Model serialization | Joblib |
| Deployment | Render |

## Run Locally

```bash
git clone https://github.com/fahim313/<repository-name>.git
cd <repository-name>
python -m venv .venv
```

Activate the environment:

```powershell
# Windows
.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

Install the dependencies and start the app:

```bash
python -m pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:7860.

## Deployment

The app is deployed on Render using `render.yaml`, which installs `requirements.txt` and starts `python app.py`. On Render, the app listens on the port given by the `PORT` environment variable.

## Project Structure

```text
heart-disease-app/
├── app.py
├── requirements.txt
├── render.yaml
├── README.md
├── best_model.pkl
├── feature_info.pkl
├── shap_explainer.pkl
└── .gitignore
```

## Limitations

- Results depend on the quality and characteristics of the training data.
- Performance on the Cleveland dataset may not carry over to other populations.
- SHAP explains the model's behavior, not medical cause and effect.
- The application has not been clinically validated.

## Future Improvements

- Evaluate more models on larger and more diverse datasets.
- Report precision, recall, F1-score and ROC-AUC.
- Replace numeric dataset codes in the form with descriptive names.

## Author

**Fahim Sahriar**: [GitHub](https://github.com/fahim313)

## Disclaimer

This application is for educational and research purposes only. It is not a substitute for professional medical advice, diagnosis or treatment.
