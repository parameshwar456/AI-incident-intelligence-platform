import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, mean_squared_error
import xgboost as xgb
import lightgbm as lgb
import joblib
import os
from datetime import datetime

class IncidentMLModels:
    def __init__(self):
        self.models_dir = 'models'
        os.makedirs(self.models_dir, exist_ok=True)
        
        # Label encoders
        self.priority_encoder = LabelEncoder()
        self.severity_encoder = LabelEncoder()
        self.department_encoder = LabelEncoder()
        self.category_encoder = LabelEncoder()
        
        # Fit encoders with all possible values
        self._initialize_encoders()
        
        # Initialize models
        self.priority_model = None
        self.severity_model = None
        self.resolution_time_model = None
        self.sla_model = None
        self.duplicate_model = None
        
        # Load or train models
        self._initialize_models()
        
        # Ensure models are trained
        self._ensure_trained()
    
    def _initialize_encoders(self):
        """Initialize encoders with all possible values"""
        
        # Define all possible values
        departments = ['IT Support', 'Network', 'Security', 'Database', 'Application', 'Cloud', 'ServiceNow']
        categories = ['Hardware', 'Software', 'Network', 'Access', 'Performance', 'Security', 'Other']
        priorities = ['Critical', 'High', 'Medium', 'Low']
        severities = ['Critical', 'High', 'Medium', 'Low']
        
        # Fit encoders
        self.department_encoder.fit(departments)
        self.category_encoder.fit(categories)
        self.priority_encoder.fit(priorities)
        self.severity_encoder.fit(severities)
        
        print("✓ Encoders initialized")
    
    def _initialize_models(self):
        """Initialize or load pre-trained models"""
        
        # Priority Classification Model (XGBoost)
        priority_path = os.path.join(self.models_dir, 'priority_model.pkl')
        if os.path.exists(priority_path):
            self.priority_model = joblib.load(priority_path)
            print("✓ Loaded priority model")
        else:
            self.priority_model = xgb.XGBClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=42
            )
            print("✓ Initialized priority model")
        
        # Severity Classification Model (Random Forest)
        severity_path = os.path.join(self.models_dir, 'severity_model.pkl')
        if os.path.exists(severity_path):
            self.severity_model = joblib.load(severity_path)
            print("✓ Loaded severity model")
        else:
            self.severity_model = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=42
            )
            print("✓ Initialized severity model")
        
        # Resolution Time Prediction (LightGBM)
        resolution_path = os.path.join(self.models_dir, 'resolution_time_model.pkl')
        if os.path.exists(resolution_path):
            self.resolution_time_model = joblib.load(resolution_path)
            print("✓ Loaded resolution time model")
        else:
            self.resolution_time_model = lgb.LGBMRegressor(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=42,
                verbose=-1
            )
            print("✓ Initialized resolution time model")
        
        # SLA Breach Prediction (XGBoost Regressor)
        sla_path = os.path.join(self.models_dir, 'sla_model.pkl')
        if os.path.exists(sla_path):
            self.sla_model = joblib.load(sla_path)
            print("✓ Loaded SLA model")
        else:
            self.sla_model = xgb.XGBRegressor(
                n_estimators=100,
                max_depth=5,
                learning_rate=0.1,
                random_state=42
            )
            print("✓ Initialized SLA model")
    
    def _ensure_trained(self):
        """Ensure models are trained"""
        
        # Check if models need training
        try:
            # Try to predict with dummy data
            dummy_features = [0] * 12
            self.priority_model.predict([dummy_features])
            print("✓ Models are already trained")
        except:
            print("⚠️ Models not trained. Training now...")
            self.train_models()
    
    def train_models(self, training_data_path='data/training_data.csv'):
        """Train all models with historical data"""
        
        if not os.path.exists(training_data_path):
            print("⚠️ No training data found. Generating synthetic data...")
            self._generate_synthetic_training_data()
            training_data_path = 'data/training_data.csv'
        
        # Load training data
        df = pd.read_csv(training_data_path)
        
        print(f"Training models with {len(df)} samples...")
        
        # Prepare features
        X, y_priority, y_severity, y_resolution, y_sla = self._prepare_features(df)
        
        # Train Priority Model
        print("Training priority classification model...")
        X_train, X_test, y_train, y_test = train_test_split(X, y_priority, test_size=0.2, random_state=42)
        self.priority_model.fit(X_train, y_train)
        accuracy = accuracy_score(y_test, self.priority_model.predict(X_test))
        print(f"  ✓ Priority model accuracy: {accuracy*100:.2f}%")
        
        # Train Severity Model
        print("Training severity classification model...")
        X_train, X_test, y_train, y_test = train_test_split(X, y_severity, test_size=0.2, random_state=42)
        self.severity_model.fit(X_train, y_train)
        accuracy = accuracy_score(y_test, self.severity_model.predict(X_test))
        print(f"  ✓ Severity model accuracy: {accuracy*100:.2f}%")
        
        # Train Resolution Time Model
        print("Training resolution time regression model...")
        X_train, X_test, y_train, y_test = train_test_split(X, y_resolution, test_size=0.2, random_state=42)
        self.resolution_time_model.fit(X_train, y_train)
        mse = mean_squared_error(y_test, self.resolution_time_model.predict(X_test))
        print(f"  ✓ Resolution time model MSE: {mse:.2f}")
        
        # Train SLA Model
        print("Training SLA breach prediction model...")
        X_train, X_test, y_train, y_test = train_test_split(X, y_sla, test_size=0.2, random_state=42)
        self.sla_model.fit(X_train, y_train)
        mse = mean_squared_error(y_test, self.sla_model.predict(X_test))
        print(f"  ✓ SLA model MSE: {mse:.2f}")
        
        # Save models
        self._save_models()
        
        print("✅ All models trained successfully!")
    
    def _prepare_features(self, df):
        """Prepare features for ML models"""
        
        # Feature engineering
        features = pd.DataFrame()
        
        # Encode categorical variables
        features['department_encoded'] = self.department_encoder.transform(df['department'])
        features['category_encoded'] = self.category_encoder.transform(df['category'])
        
        # Text features (length-based)
        features['title_length'] = df['issue_title'].str.len()
        features['description_length'] = df['issue_description'].str.len()
        features['word_count'] = df['issue_description'].str.split().str.len()
        
        # Time features
        if 'reported_date' in df.columns:
            df['reported_date'] = pd.to_datetime(df['reported_date'])
            features['hour_of_day'] = df['reported_date'].dt.hour
            features['day_of_week'] = df['reported_date'].dt.dayofweek
            features['is_weekend'] = df['reported_date'].dt.dayofweek.isin([5, 6]).astype(int)
        else:
            features['hour_of_day'] = 12
            features['day_of_week'] = 3
            features['is_weekend'] = 0
        
        # Keyword features
        features['has_urgent'] = df['issue_description'].str.contains('urgent|critical|emergency', case=False, na=False).astype(int)
        features['has_down'] = df['issue_description'].str.contains('down|outage|offline', case=False, na=False).astype(int)
        features['has_slow'] = df['issue_description'].str.contains('slow|performance', case=False, na=False).astype(int)
        features['has_error'] = df['issue_description'].str.contains('error|failed|crash', case=False, na=False).astype(int)
        
        X = features
        
        # Target variables
        y_priority = self.priority_encoder.transform(df['priority'])
        y_severity = self.severity_encoder.transform(df['severity'])
        y_resolution = df['resolution_time_hours']
        y_sla = df['sla_breach_probability']
        
        return X, y_priority, y_severity, y_resolution, y_sla
    
    def predict_priority(self, features):
        """Predict ticket priority"""
        try:
            prediction = self.priority_model.predict([features])[0]
            priority = self.priority_encoder.inverse_transform([prediction])[0]
            
            # Get confidence
            probabilities = self.priority_model.predict_proba([features])[0]
            confidence = max(probabilities) * 100
            
            return priority, confidence
        except Exception as e:
            print(f"Error in priority prediction: {e}")
            return "Medium", 50.0
    
    def predict_severity(self, features):
        """Predict ticket severity"""
        try:
            prediction = self.severity_model.predict([features])[0]
            severity = self.severity_encoder.inverse_transform([prediction])[0]
            
            # Get confidence
            probabilities = self.severity_model.predict_proba([features])[0]
            confidence = max(probabilities) * 100
            
            return severity, confidence
        except Exception as e:
            print(f"Error in severity prediction: {e}")
            return "Medium", 50.0
    
    def predict_resolution_time(self, features):
        """Predict resolution time in hours"""
        try:
            prediction = self.resolution_time_model.predict([features])[0]
            return max(0.5, prediction)  # Minimum 0.5 hours
        except Exception as e:
            print(f"Error in resolution time prediction: {e}")
            return 4.0
    
    def predict_sla_breach(self, features):
        """Predict SLA breach probability"""
        try:
            prediction = self.sla_model.predict([features])[0]
            return max(0, min(100, prediction))  # Clamp between 0-100
        except Exception as e:
            print(f"Error in SLA prediction: {e}")
            return 30.0
    
    def extract_features_from_ticket(self, ticket):
        """Extract features from a ticket for prediction"""
        
        # Department encoding
        dept = ticket.get('department', 'IT Support')
        try:
            dept_encoded = self.department_encoder.transform([dept])[0]
        except:
            dept_encoded = 0
        
        # Category encoding
        cat = ticket.get('category', 'Other')
        try:
            cat_encoded = self.category_encoder.transform([cat])[0]
        except:
            cat_encoded = 0
        
        # Text features
        title = ticket.get('issue_title', '')
        description = ticket.get('issue_description', '')
        
        title_length = len(title) if title else 0
        description_length = len(description) if description else 0
        word_count = len(description.split()) if description else 0
        
        # Time features
        now = datetime.now()
        hour_of_day = now.hour
        day_of_week = now.weekday()
        is_weekend = 1 if day_of_week in [5, 6] else 0
        
        # Keyword features
        desc_lower = description.lower() if description else ''
        has_urgent = 1 if any(word in desc_lower for word in ['urgent', 'critical', 'emergency']) else 0
        has_down = 1 if any(word in desc_lower for word in ['down', 'outage', 'offline']) else 0
        has_slow = 1 if any(word in desc_lower for word in ['slow', 'performance']) else 0
        has_error = 1 if any(word in desc_lower for word in ['error', 'failed', 'crash']) else 0
        
        features = [
            dept_encoded,
            cat_encoded,
            title_length,
            description_length,
            word_count,
            hour_of_day,
            day_of_week,
            is_weekend,
            has_urgent,
            has_down,
            has_slow,
            has_error
        ]
        
        return features
    
    def _generate_synthetic_training_data(self):
        """Generate synthetic training data for initial model training"""
        
        print("Generating synthetic training data...")
        
        np.random.seed(42)
        
        n_samples = 1000
        
        departments = ['IT Support', 'Network', 'Security', 'Database', 'Application', 'Cloud', 'ServiceNow']
        categories = ['Hardware', 'Software', 'Network', 'Access', 'Performance', 'Security', 'Other']
        priorities = ['Critical', 'High', 'Medium', 'Low']
        severities = ['Critical', 'High', 'Medium', 'Low']
        
        # Generate realistic issue titles and descriptions
        issue_templates = [
            "System is down and users cannot access",
            "Application running slow and performance degraded",
            "Error occurred while processing request",
            "Cannot login to the system",
            "Network connection is unstable",
            "Database query taking too long",
            "Security alert triggered",
            "Server not responding",
            "Access denied to shared folder",
            "Email service is not working"
        ]
        
        data = {
            'ticket_id': [f'INC{str(i).zfill(6)}' for i in range(1, n_samples + 1)],
            'department': np.random.choice(departments, n_samples),
            'category': np.random.choice(categories, n_samples),
            'priority': np.random.choice(priorities, n_samples, p=[0.1, 0.2, 0.4, 0.3]),
            'severity': np.random.choice(severities, n_samples, p=[0.15, 0.25, 0.35, 0.25]),
            'issue_title': [np.random.choice(issue_templates) for _ in range(n_samples)],
            'issue_description': [np.random.choice(issue_templates) + " " + str(np.random.randint(100, 999)) for _ in range(n_samples)],
            'resolution_time_hours': np.random.gamma(2, 4, n_samples),
            'sla_breach_probability': np.random.beta(2, 5, n_samples) * 100,
            'reported_date': pd.date_range(start='2024-01-01', periods=n_samples, freq='H')
        }
        
        df = pd.DataFrame(data)
        
        # Save
        os.makedirs('data', exist_ok=True)
        df.to_csv('data/training_data.csv', index=False)
        
        print(f"✓ Generated {n_samples} training samples")
        
        return df
    
    def _save_models(self):
        """Save all trained models"""
        
        joblib.dump(self.priority_model, os.path.join(self.models_dir, 'priority_model.pkl'))
        joblib.dump(self.severity_model, os.path.join(self.models_dir, 'severity_model.pkl'))
        joblib.dump(self.resolution_time_model, os.path.join(self.models_dir, 'resolution_time_model.pkl'))
        joblib.dump(self.sla_model, os.path.join(self.models_dir, 'sla_model.pkl'))
        
        print("✓ Models saved successfully")