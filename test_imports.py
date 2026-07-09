print("Testing module imports...")

try:
    print("\n1. Testing ml_models.py...")
    from ml_models import IncidentMLModels
    ml = IncidentMLModels()
    print("   ✓ ml_models imported successfully")
except Exception as e:
    print(f"   ✗ Error: {e}")

try:
    print("\n2. Testing ai_engine.py...")
    from ai_engine import AIEngine
    ai = AIEngine()
    print("   ✓ ai_engine imported successfully")
except Exception as e:
    print(f"   ✗ Error: {e}")

try:
    print("\n3. Testing ticket_processor.py...")
    from ticket_processor import TicketProcessor
    tp = TicketProcessor()
    print("   ✓ ticket_processor imported successfully")
except Exception as e:
    print(f"   ✗ Error: {e}")

try:
    print("\n4. Testing data_handler.py...")
    from data_handler import DataHandler
    dh = DataHandler()
    print("   ✓ data_handler imported successfully")
except Exception as e:
    print(f"   ✗ Error: {e}")

print("\n✅ All modules tested!")