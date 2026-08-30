**💰 AI Revenue Recovery System**

An AI-powered Streamlit application that predicts the recovery probability of at-risk transactions, calculates expected recoverable revenue, prioritizes recovery opportunities, and provides actionable business insights.

**🚀 Project Overview**

The AI Revenue Recovery System is designed to help businesses identify failed or at-risk transactions that have a higher likelihood of being recovered.

**The application combines:**

Machine learning-based recovery prediction

Revenue prioritization

Customer risk analysis

Interactive business dashboards

Batch CSV prediction

Model performance evaluation

User registration and login

AI-driven recovery recommendations

The demo application uses a synthetic transaction dataset generated automatically when the required SQLite transaction table is missing or invalid.

**✨ Key Features**

**📊 Executive Dashboard**

**Provides a high-level view of:
**
Total transaction value

Recovered revenue

Revenue at risk

AI expected recovery

At-risk customers

High-priority recovery cases

Recovery by customer segment

Recovery rate by segment

Risk-level distribution

Recovery by payment method

Top recovery opportunities

AI-generated business insights

**🎯 Recovery Opportunities**

Creates an AI-prioritized recovery queue based on:

Recovery probability

Transaction amount

Expected recovery value

Priority level

Days overdue

Recovery cases are classified as High, Medium, or Low priority.

The recovery report can also be downloaded as a CSV file.

**👥 Customer Risk Analysis**

Aggregates at-risk transactions by customer and provides:

Number of transactions

Total amount at risk

Maximum days overdue

Average recovery probability

Recovery risk score

Risk level

Expected recovery value

**🤖 AI Prediction**

Allows users to enter transaction and customer information manually and receive:

Recovery probability

AI recovery score

Expected recovery amount

Recovery priority

Recommended recovery action

**📤 Upload & Predict**

Users can upload a CSV file containing transaction features and receive batch predictions.

The application generates:

Recovery Probability

Recovery Score

Priority

Expected Recovery

AI Recommended Action

The prediction results can be downloaded as a CSV file.

**🧠 Model Insights**

Displays machine learning evaluation metrics including:

Accuracy

Precision

Recall

F1 Score

ROC-AUC

ROC Curve

Confusion Matrix

**💡 AI Business Insights**

Provides data-driven insights related to:

Customer segment performance

Overdue transaction behavior

High-priority recovery opportunities

Payment method recovery probability

**🔐 User Authentication**

The application includes:

User registration

Username/email login

Password hashing using PBKDF2-HMAC-SHA256

Session-based authentication

Sign-out functionality

**🧠 Machine Learning Approach**

The project uses Logistic Regression to predict whether an at-risk transaction is likely to be recovered.

Input Features

The model uses the following features:

Numerical features

amount

days_overdue

customer_tenure_months

previous_failed_payments

Categorical features

customer_segment

payment_method

product_category

region

Categorical variables are transformed using One-Hot Encoding, while numerical features are standardized using StandardScaler.

The preprocessing and model are combined using a Scikit-learn Pipeline.

Recovery Score

Recovery Score = Recovery Probability × 100

Expected Recovery

Expected Recovery = Recovery Probability × Transaction Amount

This expected recovery value is used to prioritize recovery opportunities.

**🎯 Business Prioritization Logic**

The system assigns recovery priority based on expected recovery value and predicted probability.

Priority

General Logic

High

Expected recovery ≥ ₹500 or probability ≥ 75%

Medium

Expected recovery ≥ ₹200 or probability ≥ 45%

Low

Remaining cases

The application also recommends different recovery actions depending on the predicted probability and number of overdue days.

**🛠️ Technology Stack**

Python

Streamlit — Web application framework

Pandas — Data manipulation

NumPy — Numerical computation

Scikit-learn — Machine learning

Plotly — Interactive visualizations

SQLite — Local database

Hashlib / Secrets — Password hashing and secure comparison

**📁 Suggested Project Structure**

AI-Revenue-Recovery/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
└── data/
    └── revenue.db

revenue.db is generated locally by the application. You generally should not commit a local database containing user accounts or other runtime data to GitHub.

**⚙️ Installation**

1. Clone the repository

git clone https://github.com/Manohar59/AI_Revenue_Recovery_Project/tree/main.git
cd AI-Revenue-Recovery

2. Create a virtual environment

Windows:

python -m venv venv
venv\Scripts\activate

macOS/Linux:

python3 -m venv venv
source venv/bin/activate

3. Install dependencies

pip install -r requirements.txt

4. Run the application

streamlit run app.py

The application will open in your browser.

📦 Requirements

Create a requirements.txt file containing:

streamlit
pandas
numpy
scikit-learn
plotly

SQLite, hashlib, secrets, and pathlib are part of Python's standard library and do not need to be installed separately.

**📄 CSV Upload Format**

For batch prediction, the uploaded CSV must contain these columns:

amount
days_overdue
customer_tenure_months
previous_failed_payments
customer_segment
payment_method
product_category
region

Example:

amount,days_overdue,customer_tenure_months,previous_failed_payments,customer_segment,payment_method,product_category,region
2500,12,24,1,SMB,UPI,Software,South
8500,35,48,2,Enterprise,Credit Card,Subscription,West
1200,5,8,0,SMB,Debit Card,Hardware,North

**📈 Model Evaluation**

The application evaluates the Logistic Regression model using a train/test split.

The following metrics are calculated:

Accuracy

Precision

Recall

F1 Score

ROC-AUC

Confusion Matrix

ROC Curve

The dataset is split into:

75% Training Data
25% Testing Data

with stratification and a fixed random state for reproducibility.

**🔄 Application Workflow**

Transaction Data
       ↓
Data Validation
       ↓
Feature Preprocessing
       ↓
One-Hot Encoding + Scaling
       ↓
Logistic Regression
       ↓
Recovery Probability
       ↓
Recovery Score
       ↓
Expected Recovery Value
       ↓
Priority Classification
       ↓
Recommended Recovery Action
       ↓
Business Dashboard / Reports

**⚠️ Important Notes**

This project is intended as a demonstration/portfolio application.

The included demo data is synthetic and should not be interpreted as real business performance.

For production deployment, the system should be improved with:

Real historical transaction data

Time-based model validation

Model monitoring

Feature drift detection

Proper authorization and role management

Production-grade database infrastructure

Secrets/environment-variable management

CSRF/session security considerations

Audit logging

Better password/account recovery flows

Calibration and threshold optimization based on business costs

In particular, the current model is trained when the application starts and uses a random train/test split. For a real revenue-recovery system, time-based validation and a carefully selected business decision threshold would be more appropriate.

**🔮 Future Enhancements**

Potential improvements include:

XGBoost/LightGBM comparison

Model explainability using SHAP

Automated email/SMS recovery campaigns

Customer-level behavioral features

Time-series recovery forecasting

Automated model retraining

Model monitoring dashboard

Role-based access control

Cloud database integration

REST API using FastAPI

Docker deployment

CI/CD pipeline

Production cloud deployment

**👨‍💻 Project Purpose**

This project demonstrates practical skills in:

Python development

Data preprocessing

Exploratory business analytics

Machine learning

Classification modeling

Feature engineering and preprocessing pipelines

Model evaluation

Streamlit application development

SQL/SQLite database usage

Data visualization

Business decision support

**Results:**
<img width="1917" height="1078" alt="Login Page" src="https://github.com/user-attachments/assets/5f452545-e631-449f-9f0f-a076d150613f" />
<img width="1917" height="1078" alt="Recovery Data Page" src="https://github.com/user-attachments/assets/402b5a27-fb4f-410e-8419-afc8be0bd422" />



**📜 License**

This project is available for educational and portfolio purposes. Add an appropriate open-source license if you plan to distribute the project publicly.
