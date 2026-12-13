# Heart Disease Prediction System

A Machine Learning-based web application that predicts the risk of heart disease based on user-provided health metrics. The system uses a Random Forest classifier for prediction and SHAP (SHapley Additive exPlanations) to provide insights into the factors influencing individual predictions.

## Live Demo

**[Try Heart Disease Prediction System](https://huggingface.co/spaces/250H1M/Heart-Disease-Predictor)**

## Project Overview

Heart disease is one of the major health concerns worldwide. Early risk assessment can help individuals become more aware of potential cardiovascular health issues.

This project applies machine learning techniques to analyze health-related input features and estimate the likelihood of heart disease. It also integrates Explainable AI (XAI) to make model predictions more interpretable.

## Key Features

- **Heart Disease Prediction:** Predicts heart disease risk using a trained Random Forest classifier.
- **Explainable AI (XAI):** Uses SHAP to explain the contribution of individual features to predictions.
- **Feature Impact Visualization:** Helps users understand which health metrics influence the model's output.
- **Interactive Interface:** Provides a user-friendly web interface built with Gradio.
- **Online Deployment:** Accessible through Hugging Face Spaces.

## Machine Learning Models

Several machine learning algorithms were experimented with and evaluated:

- Random Forest
- Logistic Regression
- K-Nearest Neighbors (KNN)
- Support Vector Machine (SVM)

After evaluating the models, Random Forest was selected as the primary prediction model based on its performance on the dataset.

## Model Performance

The selected Random Forest model achieved:

| Metric | Score |
|---|---:|
| Accuracy | 91.30% |

## Explainable AI with SHAP

The project integrates SHAP to interpret machine learning predictions.

SHAP helps explain how individual input features contribute to the model's output by showing their impact on a prediction.

This provides additional interpretability beyond simply displaying a predicted result.

## Dataset

The model was trained using the **Cleveland Heart Disease Dataset**.

- Dataset: Cleveland Heart Disease Dataset
- Source: [Kaggle - Heart Disease Cleveland Dataset](https://www.kaggle.com/datasets/ritwikb3/heart-disease-cleveland)

## Technical Notebook

Explore the complete data analysis, preprocessing, model training, and evaluation process:

[View Google Colab Notebook](https://colab.research.google.com/drive/1yNciS9wZeU4zBjzW4jHMqkyJlF9WbSaH?usp=sharing)

## Technology Stack

| Category | Technology |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn |
| Prediction Model | Random Forest |
| Explainable AI | SHAP |
| Web Framework | Gradio |
| Model Serialization | Joblib |
| Deployment | Hugging Face Spaces |

## Run Locally

Follow these steps to run the application on your local machine.

### 1. Clone the repository

```bash
git clone https://huggingface.co/spaces/250H1M/Heart-Disease-Predictor
cd Heart-Disease-Predictor
```

### 2. Create a virtual environment

```bash
python -m venv env
```

Activate on Windows:

```powershell
.\env\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Run the application

```bash
python app.py
```

The Gradio application will start locally. Open the URL displayed in your terminal to access the interface.

## Project Structure

```text
Heart-Disease-Predictor/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── model.pkl
├── shap_explainer.pkl
└── ...
```

*Note: The project structure above is illustrative. Actual model artifact filenames and folders may vary.*

## Limitations

- Predictions depend on the quality and characteristics of the training dataset.
- Model performance on the Cleveland dataset does not guarantee equivalent performance on other populations.
- SHAP explanations describe model behavior, not medical causation.
- The application is not a clinically validated diagnostic system.

## Future Improvements

- Evaluate additional machine learning and deep learning models.
- Improve model generalization using larger and more diverse datasets.
- Enhance explainability and feature-level insights.
- Perform more comprehensive model evaluation.

## Author

**Fahim Sahriar**

- GitHub: [fahim313](https://github.com/fahim313)
- Hugging Face: [250H1M](https://huggingface.co/250H1M)

## Disclaimer

This application is developed for educational and research purposes only. It is not a substitute for professional medical advice, diagnosis, or treatment. Always consult a qualified healthcare professional for medical concerns.