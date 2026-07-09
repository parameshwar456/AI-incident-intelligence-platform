import PyPDF2
import pandas as pd
import re
from datetime import datetime
import docx

class TicketProcessor:
    def __init__(self):
        pass
    
    def process_file(self, uploaded_file, file_type):
        """Process uploaded file and extract ticket data"""
        
        if file_type == 'pdf':
            return self._process_pdf(uploaded_file)
        elif file_type in ['xlsx', 'xls']:
            return self._process_excel(uploaded_file)
        elif file_type == 'csv':
            return self._process_csv(uploaded_file)
        else:
            raise ValueError(f"Unsupported file type: {file_type}")
    
    def _process_pdf(self, uploaded_file):
        """Extract ticket information from PDF"""
        
        # Read PDF
        pdf_reader = PyPDF2.PdfReader(uploaded_file)
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text()
        
        # Parse text to extract ticket information
        ticket = self._parse_text_to_ticket(text)
        
        return [ticket]
    
    def _process_excel(self, uploaded_file):
        """Extract tickets from Excel file"""
        
        df = pd.read_excel(uploaded_file)
        tickets = df.to_dict('records')
        
        # Ensure required fields
        for ticket in tickets:
            self._ensure_required_fields(ticket)
        
        return tickets
    
    def _process_csv(self, uploaded_file):
        """Extract tickets from CSV file"""
        
        df = pd.read_csv(uploaded_file)
        tickets = df.to_dict('records')
        
        # Ensure required fields
        for ticket in tickets:
            self._ensure_required_fields(ticket)
        
        return tickets
    
    def _parse_text_to_ticket(self, text):
        """Parse free text to extract ticket information"""
        
        ticket = {}
        
        # Extract ticket ID
        ticket_id_match = re.search(r'(?:ticket|incident|case)\s*(?:id|#|number)?\s*:?\s*([A-Z0-9]+)', text, re.IGNORECASE)
        ticket['ticket_id'] = ticket_id_match.group(1) if ticket_id_match else f"INC{datetime.now().strftime('%Y%m%d%H%M%S')}"
        
        # Extract customer name
        name_match = re.search(r'(?:customer|name|reported by)\s*:?\s*([A-Za-z\s]+)', text, re.IGNORECASE)
        ticket['customer_name'] = name_match.group(1).strip() if name_match else 'Unknown'
        
        # Extract email
        email_match = re.search(r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[A-Z|a-z]{2,}', text)
        ticket['customer_email'] = email_match.group(0) if email_match else ''
        
        # Extract department
        dept_keywords = ['IT Support', 'Network', 'Security', 'Database', 'Application', 'Cloud']
        ticket['department'] = 'IT Support'
        for dept in dept_keywords:
            if dept.lower() in text.lower():
                ticket['department'] = dept
                break
        
        # Extract category
        cat_keywords = ['Hardware', 'Software', 'Network', 'Access', 'Performance', 'Security']
        ticket['category'] = 'Other'
        for cat in cat_keywords:
            if cat.lower() in text.lower():
                ticket['category'] = cat
                break
        
        # Use full text as description
        ticket['issue_title'] = text[:100].strip()
        ticket['issue_description'] = text.strip()
        
        ticket['source'] = 'Email'
        ticket['location'] = 'Unknown'
        ticket['reported_date'] = datetime.now().strftime('%Y-%m-%d')
        
        return ticket
    
    def _ensure_required_fields(self, ticket):
        """Ensure all required fields exist"""
        
        required_fields = {
            'ticket_id': f"INC{datetime.now().strftime('%Y%m%d%H%M%S')}",
            'customer_name': 'Unknown',
            'customer_email': '',
            'department': 'IT Support',
            'category': 'Other',
            'issue_title': 'No title',
            'issue_description': 'No description',
            'source': 'Upload',
            'location': 'Unknown',
            'reported_date': datetime.now().strftime('%Y-%m-%d')
        }
        
        for field, default_value in required_fields.items():
            if field not in ticket or not ticket[field]:
                ticket[field] = default_value