# 💳 Credit Card Default Prediction System

An end-to-end Machine Learning web application that predicts whether a customer is likely to default on their next credit card payment based on customer demographics, repayment history, billing information, and previous payment records.

The project includes complete data preprocessing, feature engineering, model training, and deployment using Streamlit.

---

# 📌 Problem Statement

Financial institutions face significant losses due to customer payment defaults. Identifying high-risk customers before a default occurs enables banks to:

- Reduce financial risk
- Improve credit approval decisions
- Monitor high-risk customers
- Support better lending strategies

This project predicts the probability of credit card default using historical customer data.

---

# 🚀 Features

- Interactive Streamlit Web Application
- Real-time Credit Default Prediction
- Default Probability Score
- Risk Level Classification
- Automatic Feature Engineering
- Machine Learning Pipeline
- XGBoost Classification Model

---

# 📊 Dataset

The project uses the **UCI Credit Card Default Dataset**, containing information for 30,000 credit card holders.

The dataset includes:

- Customer Demographics
- Credit Limit
- Education
- Marital Status
- Age
- Previous Payment Status
- Previous Bill Amounts
- Previous Payment Amounts

Target Variable:

- **1** → Customer will default
- **0** → Customer will not default

---

# ⚙️ Feature Engineering

Additional features were created to improve prediction performance.

- Average Payment Delay
- Maximum Payment Delay
- Credit Utilization Ratio

---

# 🛠 Data Preprocessing

- Missing Value Analysis
- Duplicate Check
- Feature Engineering
- One-Hot Encoding
- Standard Scaling
- ColumnTransformer Pipeline

---

# 🤖 Machine Learning Models

The following models were evaluated:

- Logistic Regression
- Random Forest Classifier
- XGBoost Classifier

### Final Selected Model

✅ XGBoost Classifier

The model was selected based on overall prediction performance and generalization.

---

# 💻 Streamlit Application

The application allows users to:

- Enter customer details
- Input repayment history
- Provide bill and payment information
- Predict default probability
- View customer risk level instantly

---

# 🧰 Technologies Used

- Python
- Pandas
- NumPy
- Scikit-Learn
- XGBoost
- Streamlit
- Pickle

---

# 📂 Project Structure

```
Credit-Card-Default-Prediction/
│
├── app.py
├── preprocessor.pkl
├── xgboost_model.pkl
├── requirements.txt
├── README.md
├── Data Analysis.ipynb
└── Model Training.ipynb
```

---

# ▶️ Installation

Clone the repository

```bash
git clone https://github.com/your-username/credit-card-default-prediction.git
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the application

```bash
streamlit run app.py
```

---

# 📈 Future Improvements

- Hyperparameter Optimization
- Explainable AI using SHAP
- Model Monitoring
- REST API Deployment
- Cloud Deployment

---

# 👨‍💻 Author

**Aaditya Hole**

B.Tech Computer Engineering

Data Science & Machine Learning Enthusiast

---