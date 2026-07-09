import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from textblob import TextBlob
import re
from datetime import datetime, timedelta

class AIEngine:
    def __init__(self):
        print("Loading AI models...")
        
        # Load BERT model for semantic analysis
        try:
            self.bert_model = SentenceTransformer('all-MiniLM-L6-v2')
            print("✓ BERT model loaded")
        except Exception as e:
            print(f"⚠️ Warning: Could not load BERT model: {e}")
            self.bert_model = None
        
        # Initialize ML models
        try:
            from ml_models import IncidentMLModels
            self.ml_models = IncidentMLModels()
        except Exception as e:
            print(f"⚠️ Warning: Could not load ML models: {e}")
            self.ml_models = None
        
        # Root cause knowledge base
        self.root_cause_kb = {
            'hardware': [
                'Hardware component failure',
                'Physical damage to equipment',
                'Overheating or power issues',
                'Disk space exhaustion',
                'Memory/RAM failure'
            ],
            'software': [
                'Application bug or defect',
                'Configuration error',
                'Incompatible software version',
                'Missing dependencies',
                'Corrupt installation files'
            ],
            'network': [
                'Network connectivity issue',
                'Firewall blocking connection',
                'DNS resolution failure',
                'Bandwidth congestion',
                'Router/switch misconfiguration'
            ],
            'access': [
                'Authentication failure',
                'Expired credentials',
                'Insufficient permissions',
                'Account locked/disabled',
                'VPN connection issue'
            ],
            'performance': [
                'High CPU/memory utilization',
                'Database query optimization needed',
                'Inefficient code/algorithm',
                'Insufficient system resources',
                'Third-party service degradation'
            ],
            'security': [
                'Security policy violation',
                'Malware/virus infection',
                'Unauthorized access attempt',
                'Certificate expiration',
                'Encryption key issue'
            ]
        }
        
        # Resolution suggestions knowledge base
        self.resolution_kb = {
            'hardware': [
                'Replace the faulty hardware component',
                'Check physical connections and cables',
                'Monitor system temperature and cooling',
                'Increase disk space or add storage',
                'Run hardware diagnostics'
            ],
            'software': [
                'Update to the latest software version',
                'Review and correct configuration settings',
                'Reinstall the application',
                'Check system logs for error details',
                'Apply software patches'
            ],
            'network': [
                'Verify network cable connections',
                'Check firewall and security group rules',
                'Flush DNS cache and verify DNS settings',
                'Monitor network bandwidth usage',
                'Review router/switch configuration'
            ],
            'access': [
                'Reset user password',
                'Verify user account status',
                'Check and update user permissions',
                'Unlock user account',
                'Reconfigure VPN settings'
            ],
            'performance': [
                'Optimize database queries and indexes',
                'Increase allocated system resources',
                'Profile and optimize application code',
                'Implement caching mechanisms',
                'Scale infrastructure horizontally'
            ],
            'security': [
                'Apply security patches immediately',
                'Run anti-malware scan',
                'Review access logs for suspicious activity',
                'Renew expired certificates',
                'Update encryption keys'
            ]
        }
    
    def analyze_ticket(self, ticket):
        """Comprehensive AI analysis of a ticket"""
        
        print(f"Analyzing ticket: {ticket.get('ticket_id', 'Unknown')}")
        
        try:
            # Extract features
            if self.ml_models:
                features = self.ml_models.extract_features_from_ticket(ticket)
                
                # ML Predictions
                priority, priority_conf = self.ml_models.predict_priority(features)
                severity, severity_conf = self.ml_models.predict_severity(features)
                resolution_time = self.ml_models.predict_resolution_time(features)
                sla_breach_prob = self.ml_models.predict_sla_breach(features)
            else:
                # Fallback predictions
                priority, priority_conf = self._fallback_priority(ticket)
                severity, severity_conf = self._fallback_severity(ticket)
                resolution_time = 4.0
                sla_breach_prob = 30.0
            
        except Exception as e:
            print(f"Error in ML predictions: {e}")
            # Default values
            priority, priority_conf = "Medium", 60.0
            severity, severity_conf = "Medium", 60.0
            resolution_time = 4.0
            sla_breach_prob = 30.0
        
        # AI Analysis
        root_cause = self._analyze_root_cause(ticket)
        resolution_suggestions = self._generate_resolution_suggestions(ticket)
        business_impact = self._assess_business_impact(ticket, priority, severity)
        escalation_risk = self._assess_escalation_risk(ticket, sla_breach_prob)
        sentiment, sentiment_score = self._analyze_sentiment(ticket)
        duplicate_info = self._check_duplicates(ticket)
        email_draft = self._generate_email_response(ticket, resolution_suggestions)
        manager_summary = self._generate_manager_summary(ticket, priority, severity, root_cause)
        
        analysis_results = {
            'priority': priority,
            'priority_confidence': round(priority_conf, 2),
            'severity': severity,
            'severity_confidence': round(severity_conf, 2),
            'resolution_time_hours': round(resolution_time, 1),
            'sla_breach_probability': round(sla_breach_prob, 1),
            'root_cause': root_cause,
            'resolution_suggestions': resolution_suggestions,
            'business_impact': business_impact,
            'escalation_risk': escalation_risk,
            'sentiment': sentiment,
            'sentiment_score': sentiment_score,
            'duplicate_ticket_id': duplicate_info['ticket_id'],
            'duplicate_similarity': duplicate_info['similarity'],
            'email_draft': email_draft,
            'manager_summary': manager_summary,
            'analyzed_at': datetime.now().isoformat()
        }
        
        print(f"✓ Analysis complete: Priority={priority}, Severity={severity}")
        
        return analysis_results
    
    def _fallback_priority(self, ticket):
        """Fallback priority prediction based on keywords"""
        description = ticket.get('issue_description', '').lower()
        
        critical_words = ['critical', 'urgent', 'emergency', 'down', 'outage', 'crash']
        high_words = ['important', 'asap', 'broken', 'error', 'failed']
        
        if any(word in description for word in critical_words):
            return 'Critical', 80.0
        elif any(word in description for word in high_words):
            return 'High', 70.0
        else:
            return 'Medium', 60.0
    
    def _fallback_severity(self, ticket):
        """Fallback severity prediction"""
        description = ticket.get('issue_description', '').lower()
        
        critical_words = ['entire', 'all users', 'system wide', 'complete']
        high_words = ['multiple', 'several', 'department']
        
        if any(word in description for word in critical_words):
            return 'Critical', 75.0
        elif any(word in description for word in high_words):
            return 'High', 65.0
        else:
            return 'Medium', 55.0
    
    def _analyze_root_cause(self, ticket):
        """AI-powered root cause analysis"""
        
        category = ticket.get('category', 'Other').lower()
        description = ticket.get('issue_description', '').lower()
        
        # Get relevant root causes
        possible_causes = self.root_cause_kb.get(category, ['Unknown root cause - needs investigation'])
        
        # Use keywords to match
        best_cause = possible_causes[0]
        
        # Keyword matching
        if 'fail' in description or 'not work' in description:
            best_cause = possible_causes[0] if len(possible_causes) > 0 else 'Component failure'
        elif 'slow' in description or 'performance' in description:
            best_cause = 'Performance degradation due to resource constraints'
        elif 'error' in description or 'crash' in description:
            best_cause = 'Software error or exception'
        elif 'access' in description or 'login' in description:
            best_cause = 'Authentication or authorization issue'
        elif 'connect' in description or 'network' in description:
            best_cause = 'Network connectivity problem'
        
        return best_cause
    
    def _generate_resolution_suggestions(self, ticket):
        """Generate AI-powered resolution suggestions"""
        
        category = ticket.get('category', 'Other').lower()
        
        # Get relevant suggestions
        suggestions = self.resolution_kb.get(category, ['Contact IT support team for assistance'])
        
        # Return top 3 suggestions
        return suggestions[:3]
    
    def _assess_business_impact(self, ticket, priority, severity):
        """Assess business impact"""
        
        if priority == 'Critical' and severity == 'Critical':
            return 'High'
        elif priority in ['Critical', 'High'] or severity in ['Critical', 'High']:
            return 'Medium'
        else:
            return 'Low'
    
    def _assess_escalation_risk(self, ticket, sla_breach_prob):
        """Assess risk of escalation"""
        
        if sla_breach_prob > 70:
            return 'High'
        elif sla_breach_prob > 40:
            return 'Medium'
        else:
            return 'Low'
    
    def _analyze_sentiment(self, ticket):
        """Analyze customer sentiment using NLP"""
        
        description = ticket.get('issue_description', '')
        
        if not description:
            return 'Neutral', 0.0
        
        try:
            # Use TextBlob for sentiment analysis
            blob = TextBlob(description)
            polarity = blob.sentiment.polarity
            
            if polarity > 0.1:
                sentiment = 'Positive'
            elif polarity < -0.1:
                sentiment = 'Negative'
            else:
                sentiment = 'Neutral'
            
            return sentiment, polarity
        except Exception as e:
            print(f"Sentiment analysis error: {e}")
            return 'Neutral', 0.0
    
    def _check_duplicates(self, ticket):
        """Check for duplicate tickets using BERT embeddings"""
        
        # This is a simplified version
        # In production, you'd compare against all existing tickets
        
        return {
            'ticket_id': None,
            'similarity': 0.0
        }
    
    def _generate_email_response(self, ticket, suggestions):
        """Generate automated email response"""
        
        customer_name = ticket.get('customer_name', 'Valued Customer')
        ticket_id = ticket.get('ticket_id', 'N/A')
        issue_title = ticket.get('issue_title', 'Your reported issue')
        
        email = f"""Dear {customer_name},

Thank you for reporting the incident (Ticket ID: {ticket_id}).

We have received your request regarding: {issue_title}

Our AI-powered analysis has identified the following:

Issue Summary:
{ticket.get('issue_description', '')[:200]}...

Recommended Actions:
"""
        
        for i, suggestion in enumerate(suggestions, 1):
            email += f"{i}. {suggestion}\n"
        
        resolution_time = ticket.get('resolution_time_hours', 'TBD')
        
        email += f"""

Estimated Resolution Time: {resolution_time} hours

Our technical team is working on resolving this issue with high priority. You will receive updates as we progress.

If you have any questions or need immediate assistance, please don't hesitate to contact us.

Best regards,
IT Support Team
Ticket ID: {ticket_id}

---
This is an AI-generated response. A human agent will review your case shortly.
"""
        
        return email
    
    def _generate_manager_summary(self, ticket, priority, severity, root_cause):
        """Generate executive summary for managers"""
        
        ticket_id = ticket.get('ticket_id', 'N/A')
        customer = ticket.get('customer_name', 'Unknown')
        department = ticket.get('department', 'N/A')
        
        summary = f"""
**EXECUTIVE SUMMARY - Incident {ticket_id}**

**Customer:** {customer}  
**Department:** {department}  
**Priority:** {priority} | **Severity:** {severity}

**Situation:**  
{ticket.get('issue_description', 'No description available')[:150]}...

**Root Cause Analysis:**  
{root_cause}

**Business Impact:**  
{ticket.get('business_impact', 'Medium')} - Requires {priority.lower()} attention

**Action Required:**  
{'Immediate escalation recommended' if priority == 'Critical' else 'Monitor resolution progress'}

**SLA Status:**  
{'At risk - {:.0f}% breach probability'.format(ticket.get('sla_breach_probability', 0)) if ticket.get('sla_breach_probability', 0) > 50 else 'Within SLA'}

---
*AI-Generated Summary | {datetime.now().strftime('%Y-%m-%d %H:%M')}*
"""
        
        return summary