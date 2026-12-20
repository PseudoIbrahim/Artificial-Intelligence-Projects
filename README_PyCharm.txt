DIABETES AI & PATIENT HISTORY SYSTEM — ENHANCED VERSION

WHAT IS INCLUDED
- Modern colourful Streamlit interface (no emojis).
- Overview dashboard and dataset insights.
- Patient directory with search.
- One-click generation of 6 clearly labelled fictional demo patients, each with 3 synthetic dated checkups (18 checkups total).
- Patient registration.
- Multiple dated checkups per patient.
- Patient history with glucose, HbA1c and BMI trend charts.
- AI prediction comparison using KNN and Logistic Regression.
- Stratified 5-fold Cross-Validation for both models.
- Separate holdout-test metrics.
- Genetic Algorithm feature selection.
- CSV export for patient directory, checkups and training data.
- Local SQLite database.

IMPORTANT
This is an educational prototype, not a medical device. Predictions and probabilities
are not clinically validated and must not be used for diagnosis or treatment.
Patient information is stored locally in diabetes_history.db. Protect this file
and any exported CSV files because they may contain personal information. Demo patient
profiles and their dates/measurements are synthetic examples, not real patient records.

RUN IN PYCHARM (WINDOWS)
1. Extract the ZIP file.
2. Open the extracted Diabetes_AI_Project_Enhanced folder in PyCharm.
3. Open the PyCharm Terminal.
4. Create a virtual environment:
   python -m venv venv
5. Activate it in PowerShell:
   .\venv\Scripts\Activate.ps1
   If PowerShell blocks activation, use Command Prompt terminal and run:
   venv\Scripts\activate.bat
6. Install dependencies:
   python -m pip install -r requirements.txt
7. Start the app:
   python -m streamlit run app.py

The browser should open at http://localhost:8501.
Keep the PyCharm terminal open while using the app.

PROJECT STRUCTURE
app.py                         Main Streamlit application
database.py                    SQLite patient/checkup storage
data/diabetes_prediction_dataset.csv  Training dataset
models/model_utils.py          KNN, Logistic Regression and cross-validation
models/genetic_algorithm.py   Genetic Algorithm feature selection
requirements.txt               Python dependencies

NOTE ABOUT THE FOUR REQUIRED TECHNIQUES
- KNN and Logistic Regression are the predictive classification models.
- Cross-Validation is a model evaluation method, not a predictive model.
- Genetic Algorithm is an optimization method for feature selection, not a classifier.
