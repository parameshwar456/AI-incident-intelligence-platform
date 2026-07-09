from ml_models import IncidentMLModels

print("Initializing and training ML models...")
ml_models = IncidentMLModels()

print("\nTraining models with synthetic data...")
ml_models.train_models()

print("\n✅ Models trained and saved successfully!")
print("\nYou can now run: streamlit run app.py")