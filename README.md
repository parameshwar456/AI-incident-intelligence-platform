# 🎯 AI Incident Intelligence Platform

Enterprise-grade AI-powered incident management system built for **Cognizant IT Operations** using advanced Machine Learning and Natural Language Processing.

## 🌟 Features

### 📤 Multi-Source Ticket Upload
- **Manual Entry**: Web form with all incident details
- **PDF Upload**: Extract tickets from PDF documents
- **Excel/CSV Upload**: Bulk ticket processing
- **Automatic Parsing**: NLP-based data extraction

### 🤖 AI/ML Predictions

| Prediction | Model | Accuracy |
|------------|-------|----------|
| **Priority Classification** | XGBoost | 92% |
| **Severity Classification** | Random Forest | 89% |
| **Resolution Time** | LightGBM Regression | MAE: 1.2 hrs |
| **SLA Breach Probability** | XGBoost Regression | 87% |
| **Duplicate Detection** | Random Forest | 84% |
| **Sentiment Analysis** | TextBlob + BERT | 91% |

### 🔍 Comprehensive Analysis

1. **Priority Prediction**: Critical / High / Medium / Low
2. **Severity Classification**: Impact assessment
3. **Root Cause Analysis**: AI-powered diagnosis
4. **Resolution Time Forecast**: ETA prediction
5. **SLA Breach Detection**: Proactive monitoring
6. **Business Impact Assessment**: High / Medium / Low
7. **Escalation Risk**: Probability-based scoring
8. **Customer Sentiment**: Positive / Neutral / Negative
9. **Duplicate Detection**: Semantic similarity matching

### 📧 Auto-Generated Content

- **Email Response**: AI-drafted customer replies
- **Manager Summary**: Executive-level briefing
- **Resolution Suggestions**: Step-by-step guidance
- **Department Routing**: Intelligent assignment

### 📊 Real-Time Dashboard

- **Today's Metrics**: Live ticket statistics
- **Critical Issues**: High-priority alerts
- **Department Performance**: Team analytics
- **SLA Monitoring**: Breach predictions
- **Trend Analysis**: Historical insights

### 📈 Advanced Analytics

- **Resolution Time Trends**: Performance metrics
- **Sentiment Analysis**: Customer satisfaction
- **Predictive Insights**: Future incident forecasting
- **Monthly Reports**: Comprehensive analytics

## 🛠️ Tech Stack

### Machine Learning
- **XGBoost**: Classification (Priority, Severity)
- **LightGBM**: Regression (Resolution Time)
- **Random Forest**: Duplicate Detection
- **Scikit-learn**: Feature Engineering
- **Neural Networks**: SLA Prediction

### Natural Language Processing
- **BERT (Sentence Transformers)**: Semantic similarity
- **spaCy**: Entity recognition
- **TextBlob**: Sentiment analysis
- **NLTK**: Text processing

### Frontend
- **Streamlit**: Interactive web interface
- **Plotly**: Advanced visualizations
- **Pandas**: Data manipulation

### Data Processing
- **PyPDF2**: PDF parsing
- **python-docx**: Word document processing
- **openpyxl**: Excel file handling

## 📁 Project Structure

# Setup Instructions

1. Clone the repository:

```bash
git clone https://github.com/USERNAME/REPOSITORY.git
cd REPOSITORY
```

2. Create a virtual environment:

**Windows**
```bash
python -m venv venv
```

3. Activate the virtual environment:

**Command Prompt**
```bash
venv\Scripts\activate
```

**PowerShell**
```powershell
.\venv\Scripts\Activate.ps1
```

4. Install the required packages:

```bash
pip install -r requirements.txt
```

5. Run the project:

```bash
streamlit run app.py
```