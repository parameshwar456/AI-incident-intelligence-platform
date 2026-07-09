import pandas as pd
import json
import os
import numpy as np
from datetime import datetime

class DataHandler:
    def __init__(self):
        self.data_dir = 'data'
        self.tickets_dir = os.path.join(self.data_dir, 'tickets')
        
        # Create directories
        os.makedirs(self.tickets_dir, exist_ok=True)
    
    def save_ticket(self, ticket):
        """Save ticket to JSON file"""
        
        ticket_id = ticket.get('ticket_id', datetime.now().strftime('%Y%m%d%H%M%S'))
        filename = f"{ticket_id}.json"
        filepath = os.path.join(self.tickets_dir, filename)
        
        # Convert NumPy types to Python native types
        ticket_clean = self._convert_numpy_types(ticket)
        
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(ticket_clean, f, indent=2, default=self._json_serializer, ensure_ascii=False)
            print(f"✓ Saved ticket: {ticket_id}")
        except Exception as e:
            print(f"✗ Error saving ticket {ticket_id}: {e}")
    
    def load_tickets(self):
        """Load all tickets from storage"""
        
        tickets = []
        
        if not os.path.exists(self.tickets_dir):
            print("⚠️ Tickets directory doesn't exist, creating...")
            os.makedirs(self.tickets_dir, exist_ok=True)
            return tickets
        
        ticket_files = [f for f in os.listdir(self.tickets_dir) if f.endswith('.json')]
        
        if not ticket_files:
            print("ℹ️ No ticket files found")
            return tickets
        
        print(f"Loading {len(ticket_files)} ticket(s)...")
        
        for filename in ticket_files:
            filepath = os.path.join(self.tickets_dir, filename)
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    content = f.read()
                    
                    # Check if file is empty
                    if not content.strip():
                        print(f"⚠️ Skipping empty file: {filename}")
                        continue
                    
                    # Try to parse JSON
                    ticket = json.loads(content)
                    tickets.append(ticket)
                    
            except json.JSONDecodeError as e:
                print(f"✗ JSON error in {filename}: {e}")
                # Move corrupted file to backup
                backup_path = filepath + '.corrupted'
                try:
                    os.rename(filepath, backup_path)
                    print(f"  → Moved to {backup_path}")
                except:
                    pass
                    
            except Exception as e:
                print(f"✗ Error loading {filename}: {e}")
        
        print(f"✓ Loaded {len(tickets)} ticket(s) successfully")
        return tickets
    
    def get_ticket_by_id(self, ticket_id):
        """Get specific ticket by ID"""
        
        filename = f"{ticket_id}.json"
        filepath = os.path.join(self.tickets_dir, filename)
        
        if os.path.exists(filepath):
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception as e:
                print(f"Error loading ticket {ticket_id}: {e}")
                return None
        
        return None
    
    def export_to_csv(self, tickets, filepath):
        """Export tickets to CSV"""
        
        try:
            df = pd.DataFrame(tickets)
            df.to_csv(filepath, index=False)
            print(f"✓ Exported to CSV: {filepath}")
        except Exception as e:
            print(f"✗ Error exporting to CSV: {e}")
    
    def export_to_excel(self, tickets, filepath):
        """Export tickets to Excel"""
        
        try:
            df = pd.DataFrame(tickets)
            df.to_excel(filepath, index=False)
            print(f"✓ Exported to Excel: {filepath}")
        except Exception as e:
            print(f"✗ Error exporting to Excel: {e}")
    
    def clear_all_tickets(self):
        """Delete all ticket files (for testing)"""
        
        if os.path.exists(self.tickets_dir):
            for filename in os.listdir(self.tickets_dir):
                filepath = os.path.join(self.tickets_dir, filename)
                try:
                    os.remove(filepath)
                    print(f"✓ Deleted: {filename}")
                except Exception as e:
                    print(f"✗ Error deleting {filename}: {e}")
    
    def _convert_numpy_types(self, obj):
        """Convert NumPy types to Python native types"""
        
        if isinstance(obj, dict):
            return {key: self._convert_numpy_types(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [self._convert_numpy_types(item) for item in obj]
        elif isinstance(obj, (np.integer, np.int32, np.int64)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.bool_, bool)):
            return bool(obj)
        elif pd.isna(obj):
            return None
        else:
            return obj
    
    def _json_serializer(self, obj):
        """Custom JSON serializer for objects not serializable by default"""
        
        if isinstance(obj, (np.integer, np.int32, np.int64)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.bool_, bool)):
            return bool(obj)
        elif isinstance(obj, datetime):
            return obj.isoformat()
        elif pd.isna(obj):
            return None
        elif hasattr(obj, '__dict__'):
            return obj.__dict__
        else:
            # Return string representation instead of raising error
            return str(obj)