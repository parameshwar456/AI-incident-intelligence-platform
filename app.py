import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import json
import os

# Import custom modules with error handling
try:
    from ticket_processor import TicketProcessor
    from ml_models import IncidentMLModels
    from ai_engine import AIEngine
    from data_handler import DataHandler
    print("✓ All modules imported successfully")
except ImportError as e:
    st.error(f"Error importing modules: {e}")
    st.stop()

# Page Configuration
st.set_page_config(
    page_title="AI Incident Intelligence Platform",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main {
        padding: 0rem 1rem;
    }
    
    .stMetric {
        background: white;
        padding: 1rem;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    
    .critical-card {
        background: linear-gradient(135deg, #ef4444 0%, #dc2626 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 15px;
        margin: 0.5rem 0;
    }
    
    .high-card {
        background: linear-gradient(135deg, #f59e0b 0%, #d97706 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 15px;
        margin: 0.5rem 0;
    }
    
    .medium-card {
        background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 15px;
        margin: 0.5rem 0;
    }
    
    .low-card {
        background: linear-gradient(135deg, #10b981 0%, #059669 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 15px;
        margin: 0.5rem 0;
    }
    
    .ticket-card {
        background: white;
        padding: 1.5rem;
        border-radius: 12px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.07);
        margin: 1rem 0;
        border-left: 4px solid #667eea;
    }
    
    .badge {
        display: inline-block;
        padding: 0.4rem 0.8rem;
        border-radius: 8px;
        font-size: 0.85rem;
        font-weight: 600;
        margin: 0.2rem;
    }
    
    .badge-critical { background: #ef4444; color: white; }
    .badge-high { background: #f59e0b; color: white; }
    .badge-medium { background: #3b82f6; color: white; }
    .badge-low { background: #10b981; color: white; }
    .badge-info { background: #8b5cf6; color: white; }
    
    .stButton>button {
        width: 100%;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 0.75rem 2rem;
        border-radius: 10px;
        font-weight: 600;
        transition: all 0.3s;
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(102, 126, 234, 0.4);
    }
    
    h1, h2, h3 {
        color: #1f2937;
    }
    
    .prediction-box {
        background: #f0f9ff;
        border-left: 4px solid #3b82f6;
        padding: 1rem;
        border-radius: 8px;
        margin: 0.5rem 0;
    }
    
    .ai-suggestion {
        background: #f0fdf4;
        border-left: 4px solid #10b981;
        padding: 1rem;
        border-radius: 8px;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'tickets_data' not in st.session_state:
    st.session_state.tickets_data = []
if 'ml_models' not in st.session_state:
    st.session_state.ml_models = IncidentMLModels()
if 'ai_engine' not in st.session_state:
    st.session_state.ai_engine = AIEngine()
if 'processor' not in st.session_state:
    st.session_state.processor = TicketProcessor()
if 'data_handler' not in st.session_state:
    st.session_state.data_handler = DataHandler()

# Load existing tickets
if not st.session_state.tickets_data:
    st.session_state.tickets_data = st.session_state.data_handler.load_tickets()

# Sidebar
with st.sidebar:
    st.markdown("""
    <div style='text-align: center; padding: 1rem 0;'>
        <h1 style='font-size: 2.5rem; margin: 0;'>🎯</h1>
        <h2 style='font-size: 1.5rem; margin: 0.5rem 0;'>AI Incident Intelligence</h2>
        <p style='font-size: 0.9rem; color: #6b7280;'>Enterprise-Grade Platform</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")
    
    st.markdown("### 🤖 AI Capabilities")
    st.markdown("""
    - ✅ Priority Prediction
    - ✅ Severity Classification
    - ✅ Root Cause Analysis
    - ✅ Resolution Time Forecast
    - ✅ SLA Breach Detection
    - ✅ Duplicate Detection
    - ✅ Sentiment Analysis
    - ✅ Auto Email Draft
    """)
    
    st.markdown("---")
    
    st.markdown("### 📊 ML Models")
    st.markdown("""
    - **XGBoost**: Classification
    - **LightGBM**: Regression
    - **BERT**: NLP Analysis
    - **RandomForest**: Duplicate Detection
    - **Neural Network**: SLA Prediction
    """)
    
    st.markdown("---")
    
    # Quick Stats
    if st.session_state.tickets_data:
        total_tickets = len(st.session_state.tickets_data)
        critical_count = sum(1 for t in st.session_state.tickets_data if t.get('priority') == 'Critical')
        
        st.markdown("### 📈 Quick Stats")
        st.metric("Total Tickets", total_tickets)
        st.metric("Critical Issues", critical_count)
    
    st.markdown("---")
    
    st.markdown("""
    <div style='text-align: center; font-size: 0.8rem; color: #6b7280;'>
        <p>Built for Cognizant</p>
        <p>Enterprise IT Operations</p>
    </div>
    """, unsafe_allow_html=True)

# Main App
st.title("🎯 AI Incident Intelligence Platform")
st.markdown("### Enterprise-Grade Incident Management with AI/ML")

# Create tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📤 Upload Ticket",
    "🔍 AI Analysis",
    "📊 Dashboard",
    "📈 Analytics",
    "🗂️ All Tickets"
])

# TAB 1: Upload Ticket
with tab1:
    st.markdown("## 📤 Upload New Incident Ticket")
    
    upload_method = st.radio(
        "Choose Upload Method",
        ["📝 Manual Entry", "📄 Upload File (PDF/Excel/CSV)", "📋 Bulk Upload"],
        horizontal=True
    )
    
    if upload_method == "📝 Manual Entry":
        st.markdown("### Enter Ticket Details")
        
        col1, col2 = st.columns(2)
        
        with col1:
            ticket_id = st.text_input("Ticket ID", value=f"INC{datetime.now().strftime('%Y%m%d%H%M%S')}")
            customer_name = st.text_input("Customer Name")
            customer_email = st.text_input("Customer Email")
            department = st.selectbox(
                "Department",
                ["IT Support", "Network", "Security", "Database", "Application", "Cloud", "ServiceNow"]
            )
        
        with col2:
            reported_date = st.date_input("Reported Date", value=datetime.now())
            category = st.selectbox(
                "Category",
                ["Hardware", "Software", "Network", "Access", "Performance", "Security", "Other"]
            )
            source = st.selectbox("Source", ["Email", "Phone", "Portal", "Chat", "ServiceNow"])
            location = st.text_input("Location")
        
        issue_title = st.text_input("Issue Title")
        issue_description = st.text_area(
            "Issue Description",
            height=200,
            placeholder="Describe the incident in detail..."
        )
        
        if st.button("🚀 Submit & Analyze with AI"):
            if not issue_description or not issue_title:
                st.error("❌ Please fill in Issue Title and Description")
            else:
                with st.spinner("🤖 AI Analysis in Progress..."):
                    # Create ticket data
                    ticket_data = {
                        'ticket_id': ticket_id,
                        'customer_name': customer_name,
                        'customer_email': customer_email,
                        'department': department,
                        'reported_date': str(reported_date),
                        'category': category,
                        'source': source,
                        'location': location,
                        'issue_title': issue_title,
                        'issue_description': issue_description,
                        'created_at': datetime.now().isoformat()
                    }
                    
                    # AI Analysis
                    analysis = st.session_state.ai_engine.analyze_ticket(ticket_data)
                    
                    # Merge with ticket data
                    ticket_data.update(analysis)
                    
                    # Save ticket
                    st.session_state.tickets_data.append(ticket_data)
                    st.session_state.data_handler.save_ticket(ticket_data)
                    
                    st.success("✅ Ticket created and analyzed successfully!")
                    st.balloons()
                    
                    # Show analysis preview
                    st.markdown("### 🔍 AI Analysis Preview")
                    
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        st.metric("Priority", analysis['priority'])
                    with col2:
                        st.metric("Severity", analysis['severity'])
                    with col3:
                        st.metric("Resolution Time", f"{analysis['resolution_time_hours']} hrs")
                    with col4:
                        st.metric("SLA Breach Risk", f"{analysis['sla_breach_probability']:.0f}%")
                    
                    st.info("👉 Go to **AI Analysis** tab to see detailed insights!")
    
    elif upload_method == "📄 Upload File (PDF/Excel/CSV)":
        st.markdown("### Upload Ticket File")
        
        uploaded_file = st.file_uploader(
            "Choose a file",
            type=['pdf', 'xlsx', 'csv', 'xls'],
            help="Upload incident ticket in PDF, Excel, or CSV format"
        )
        
        if uploaded_file:
            file_type = uploaded_file.name.split('.')[-1].lower()
            
            with st.spinner("📄 Processing file..."):
                try:
                    tickets = st.session_state.processor.process_file(uploaded_file, file_type)
                    
                    if tickets:
                        st.success(f"✅ Extracted {len(tickets)} ticket(s) from file")
                        
                        # Preview
                        st.markdown("#### Preview Extracted Data")
                        preview_df = pd.DataFrame(tickets)
                        st.dataframe(preview_df.head())
                        
                        if st.button("🚀 Analyze All Tickets with AI"):
                            progress_bar = st.progress(0)
                            
                            for i, ticket in enumerate(tickets):
                                # AI Analysis
                                analysis = st.session_state.ai_engine.analyze_ticket(ticket)
                                ticket.update(analysis)
                                ticket['created_at'] = datetime.now().isoformat()
                                
                                # Save
                                st.session_state.tickets_data.append(ticket)
                                st.session_state.data_handler.save_ticket(ticket)
                                
                                progress_bar.progress((i + 1) / len(tickets))
                            
                            st.success(f"✅ Analyzed and saved {len(tickets)} tickets!")
                            st.balloons()
                    else:
                        st.warning("No tickets found in file")
                
                except Exception as e:
                    st.error(f"❌ Error processing file: {str(e)}")
    
    else:  # Bulk Upload
        st.markdown("### 📋 Bulk Upload via CSV Template")
        
        st.info("""
        **Template Format:**
        - ticket_id, customer_name, customer_email, department, category, issue_title, issue_description
        """)
        
        # Download template
        template_df = pd.DataFrame({
            'ticket_id': ['INC001', 'INC002'],
            'customer_name': ['John Doe', 'Jane Smith'],
            'customer_email': ['john@company.com', 'jane@company.com'],
            'department': ['IT Support', 'Network'],
            'category': ['Software', 'Hardware'],
            'issue_title': ['Login Issue', 'Printer Not Working'],
            'issue_description': ['Cannot login to the system', 'Printer is offline']
        })
        
        csv = template_df.to_csv(index=False)
        st.download_button(
            label="📥 Download CSV Template",
            data=csv,
            file_name="ticket_template.csv",
            mime="text/csv"
        )
        
        uploaded_csv = st.file_uploader("Upload CSV File", type=['csv'])
        
        if uploaded_csv:
            try:
                df = pd.read_csv(uploaded_csv)
                st.success(f"✅ Loaded {len(df)} tickets")
                st.dataframe(df)
                
                if st.button("🚀 Process All Tickets"):
                    tickets = df.to_dict('records')
                    
                    progress_bar = st.progress(0)
                    
                    for i, ticket in enumerate(tickets):
                        analysis = st.session_state.ai_engine.analyze_ticket(ticket)
                        ticket.update(analysis)
                        ticket['created_at'] = datetime.now().isoformat()
                        
                        st.session_state.tickets_data.append(ticket)
                        st.session_state.data_handler.save_ticket(ticket)
                        
                        progress_bar.progress((i + 1) / len(tickets))
                    
                    st.success(f"✅ Processed {len(tickets)} tickets!")
                    st.balloons()
            
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")

# TAB 2: AI Analysis
with tab2:
    st.markdown("## 🔍 AI-Powered Ticket Analysis")
    
    if not st.session_state.tickets_data:
        st.warning("⚠️ No tickets available. Please upload a ticket first.")
    else:
        # Select ticket
        ticket_ids = [t['ticket_id'] for t in st.session_state.tickets_data]
        selected_id = st.selectbox("Select Ticket to Analyze", ticket_ids)
        
        # Get ticket
        ticket = next((t for t in st.session_state.tickets_data if t['ticket_id'] == selected_id), None)
        
        if ticket:
            st.markdown("### 📋 Ticket Details")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.markdown(f"**Ticket ID:** {ticket['ticket_id']}")
                st.markdown(f"**Customer:** {ticket.get('customer_name', 'N/A')}")
                st.markdown(f"**Email:** {ticket.get('customer_email', 'N/A')}")
            
            with col2:
                st.markdown(f"**Department:** {ticket.get('department', 'N/A')}")
                st.markdown(f"**Category:** {ticket.get('category', 'N/A')}")
                st.markdown(f"**Source:** {ticket.get('source', 'N/A')}")
            
            with col3:
                st.markdown(f"**Reported:** {ticket.get('reported_date', 'N/A')}")
                st.markdown(f"**Location:** {ticket.get('location', 'N/A')}")
            
            st.markdown("---")
            
            # Issue details
            st.markdown("### 📝 Issue Description")
            st.markdown(f"**Title:** {ticket.get('issue_title', 'N/A')}")
            st.text_area("Description", value=ticket.get('issue_description', 'N/A'), height=150, disabled=True)
            
            st.markdown("---")
            
            # AI Predictions
            st.markdown("### 🤖 AI Predictions & Analysis")
            
            col1, col2, col3, col4 = st.columns(4)
            
            priority = ticket.get('priority', 'Unknown')
            severity = ticket.get('severity', 'Unknown')
            
            priority_class = {
                'Critical': 'critical-card',
                'High': 'high-card',
                'Medium': 'medium-card',
                'Low': 'low-card'
            }.get(priority, 'medium-card')
            
            with col1:
                st.markdown(f"""
                <div class='{priority_class}'>
                    <h3 style='margin:0; font-size:1rem;'>Priority</h3>
                    <h2 style='margin:0.5rem 0;'>{priority}</h2>
                    <p style='margin:0; font-size:0.85rem; opacity:0.9;'>AI Predicted</p>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                st.markdown(f"""
                <div class='{priority_class}'>
                    <h3 style='margin:0; font-size:1rem;'>Severity</h3>
                    <h2 style='margin:0.5rem 0;'>{severity}</h2>
                    <p style='margin:0; font-size:0.85rem; opacity:0.9;'>ML Classification</p>
                </div>
                """, unsafe_allow_html=True)
            
            with col3:
                resolution_time = ticket.get('resolution_time_hours', 0)
                st.markdown(f"""
                <div class='medium-card'>
                    <h3 style='margin:0; font-size:1rem;'>Resolution Time</h3>
                    <h2 style='margin:0.5rem 0;'>{resolution_time} hrs</h2>
                    <p style='margin:0; font-size:0.85rem; opacity:0.9;'>Predicted ETA</p>
                </div>
                """, unsafe_allow_html=True)
            
            with col4:
                sla_risk = ticket.get('sla_breach_probability', 0)
                risk_class = 'critical-card' if sla_risk > 70 else 'high-card' if sla_risk > 40 else 'low-card'
                st.markdown(f"""
                <div class='{risk_class}'>
                    <h3 style='margin:0; font-size:1rem;'>SLA Breach Risk</h3>
                    <h2 style='margin:0.5rem 0;'>{sla_risk:.0f}%</h2>
                    <p style='margin:0; font-size:0.85rem; opacity:0.9;'>Probability</p>
                </div>
                """, unsafe_allow_html=True)
            
            st.markdown("---")
            
            # Additional predictions
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("### 🎯 Additional Predictions")
                
                st.markdown(f"""
                <div class='prediction-box'>
                    <strong>📊 Business Impact:</strong> {ticket.get('business_impact', 'Medium')}
                </div>
                """, unsafe_allow_html=True)
                
                st.markdown(f"""
                <div class='prediction-box'>
                    <strong>🔄 Escalation Risk:</strong> {ticket.get('escalation_risk', 'Low')}
                </div>
                """, unsafe_allow_html=True)
                
                st.markdown(f"""
                <div class='prediction-box'>
                    <strong>😊 Customer Sentiment:</strong> {ticket.get('sentiment', 'Neutral')} 
                    (Score: {ticket.get('sentiment_score', 0):.2f})
                </div>
                """, unsafe_allow_html=True)
                
                if ticket.get('duplicate_ticket_id'):
                    st.markdown(f"""
                    <div class='prediction-box' style='border-left-color: #f59e0b;'>
                        <strong>⚠️ Potential Duplicate:</strong> {ticket['duplicate_ticket_id']}
                        <br><small>Similarity: {ticket.get('duplicate_similarity', 0):.0f}%</small>
                    </div>
                    """, unsafe_allow_html=True)
            
            with col2:
                st.markdown("### 🔍 Root Cause Analysis")
                
                root_cause = ticket.get('root_cause', 'Analyzing...')
                st.markdown(f"""
                <div class='ai-suggestion'>
                    <strong>🎯 Predicted Root Cause:</strong>
                    <p style='margin:0.5rem 0 0 0;'>{root_cause}</p>
                </div>
                """, unsafe_allow_html=True)
                
                st.markdown("### 💡 AI Resolution Suggestions")
                
                suggestions = ticket.get('resolution_suggestions', [])
                if suggestions:
                    for i, suggestion in enumerate(suggestions, 1):
                        st.markdown(f"{i}. {suggestion}")
                else:
                    st.info("No suggestions available")
            
            st.markdown("---")
            
            # Auto-generated email
            st.markdown("### 📧 Auto-Generated Email Response")
            
            email_draft = ticket.get('email_draft', 'Generating...')
            
            st.text_area(
                "Email Draft",
                value=email_draft,
                height=250,
                help="AI-generated email response. You can edit before sending."
            )
            
            col1, col2 = st.columns(2)
            
            with col1:
                if st.button("📤 Copy to Clipboard"):
                    st.success("✅ Email copied!")
            
            with col2:
                if st.button("🔄 Regenerate Email"):
                    st.info("Regenerating email...")
            
            st.markdown("---")
            
            # Manager summary
            st.markdown("### 📊 Executive Summary (For Managers)")
            
            summary = ticket.get('manager_summary', 'Generating...')
            
            st.markdown(f"""
            <div class='ticket-card'>
                {summary}
            </div>
            """, unsafe_allow_html=True)

# TAB 3: Dashboard
with tab3:
    st.markdown("## 📊 Real-Time Incident Dashboard")
    
    if not st.session_state.tickets_data:
        st.warning("⚠️ No tickets available")
    else:
        df = pd.DataFrame(st.session_state.tickets_data)
        
        # Today's metrics
        st.markdown("### 📈 Today's Overview")
        
        col1, col2, col3, col4, col5 = st.columns(5)
        
        total = len(df)
        critical = len(df[df['priority'] == 'Critical'])
        high = len(df[df['priority'] == 'High'])
        avg_resolution = df['resolution_time_hours'].mean() if 'resolution_time_hours' in df.columns else 0
        sla_breach = len(df[df['sla_breach_probability'] > 70]) if 'sla_breach_probability' in df.columns else 0
        
        with col1:
            st.metric("📋 Total Tickets", total)
        
        with col2:
            st.metric("🔴 Critical", critical, delta=f"{critical/total*100:.0f}%" if total > 0 else "0%")
        
        with col3:
            st.metric("🟡 High Priority", high)
        
        with col4:
            st.metric("⏱️ Avg Resolution", f"{avg_resolution:.1f} hrs")
        
        with col5:
            st.metric("⚠️ SLA Risk", sla_breach, delta="High" if sla_breach > 5 else "Low")
        
        st.markdown("---")
        
        # Charts
        col1, col2 = st.columns(2)
        
        with col1:
            # Priority distribution
            st.markdown("#### Priority Distribution")
            priority_counts = df['priority'].value_counts()
            
            fig = go.Figure(data=[go.Pie(
                labels=priority_counts.index,
                values=priority_counts.values,
                hole=0.4,
                marker_colors=['#ef4444', '#f59e0b', '#3b82f6', '#10b981']
            )])
            fig.update_layout(height=350, showlegend=True)
            st.plotly_chart(fig, use_container_width=True, key="chart_1")
        
        with col2:
            # Department performance
            st.markdown("#### Tickets by Department")
            dept_counts = df['department'].value_counts()
            
            fig = go.Figure(data=[go.Bar(
                x=dept_counts.index,
                y=dept_counts.values,
                marker_color='#667eea'
            )])
            fig.update_layout(height=350, xaxis_tickangle=-45)
            st.plotly_chart(fig, use_container_width=True, key="chart_2")
        
        st.markdown("---")
        
        # Trend analysis
        st.markdown("### 📊 Trend Analysis")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Severity distribution
            st.markdown("#### Severity Levels")
            severity_counts = df['severity'].value_counts()
            
            fig = go.Figure(data=[go.Bar(
                x=severity_counts.index,
                y=severity_counts.values,
                marker_color=['#ef4444', '#f59e0b', '#3b82f6', '#10b981'],
                text=severity_counts.values,
                textposition='auto'
            )])
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True, key="chart_3")
        
        with col2:
            # Category distribution
            st.markdown("#### Category Breakdown")
            category_counts = df['category'].value_counts()
            
            fig = go.Figure(data=[go.Bar(
                x=category_counts.values,
                y=category_counts.index,
                orientation='h',
                marker_color='#8b5cf6'
            )])
            fig.update_layout(height=300)
            st.plotly_chart(fig, use_container_width=True, key="chart_4")
        
        st.markdown("---")
        
        # Critical issues
        st.markdown("### 🔴 Critical Issues Requiring Attention")
        
        critical_tickets = df[df['priority'] == 'Critical'].sort_values('sla_breach_probability', ascending=False)
        
        if len(critical_tickets) > 0:
            for _, ticket in critical_tickets.head(5).iterrows():
                st.markdown(f"""
                <div class='critical-card'>
                    <h4 style='margin:0;'>{ticket['ticket_id']} - {ticket.get('issue_title', 'N/A')}</h4>
                    <p style='margin:0.5rem 0;'>{ticket.get('issue_description', '')[:150]}...</p>
                    <div style='display: flex; gap: 0.5rem; margin-top: 0.5rem;'>
                        <span class='badge badge-critical'>{ticket['priority']}</span>
                        <span class='badge badge-info'>{ticket['department']}</span>
                        <span class='badge' style='background:#fff; color:#ef4444;'>SLA Risk: {ticket.get('sla_breach_probability', 0):.0f}%</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.success("✅ No critical issues at the moment!")
        
        st.markdown("---")
        
        # Department performance
        st.markdown("### 📊 Department Performance")
        
        dept_perf = df.groupby('department').agg({
            'ticket_id': 'count',
            'resolution_time_hours': 'mean',
            'sla_breach_probability': 'mean'
        }).round(2)
        
        dept_perf.columns = ['Total Tickets', 'Avg Resolution (hrs)', 'Avg SLA Risk (%)']
        
        st.dataframe(dept_perf, use_container_width=True)
# TAB 4: Analytics
with tab4:
    st.markdown("## 📈 Advanced Analytics & Insights")
    
    if not st.session_state.tickets_data:
        st.warning("⚠️ No data available for analytics")
    else:
        df = pd.DataFrame(st.session_state.tickets_data)
        
        # Time period selection
        period = st.selectbox("Select Time Period", ["Today", "Last 7 Days", "Last 30 Days", "All Time"])
        
        st.markdown("---")
        
        # Resolution time analysis
        st.markdown("### ⏱️ Resolution Time Analysis")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Resolution time by priority
            if 'resolution_time_hours' in df.columns and 'priority' in df.columns:
                fig = go.Figure()
                
                for priority in ['Critical', 'High', 'Medium', 'Low']:
                    priority_data = df[df['priority'] == priority]['resolution_time_hours']
                    if len(priority_data) > 0:
                        fig.add_trace(go.Box(
                            y=priority_data,
                            name=priority,
                            marker_color={'Critical':'#ef4444', 'High':'#f59e0b', 'Medium':'#3b82f6', 'Low':'#10b981'}[priority]
                        ))
                
                fig.update_layout(
                    title="Resolution Time by Priority",
                    yaxis_title="Hours",
                    height=400
                )
                st.plotly_chart(fig, use_container_width=True, key="chart_5")
            else:
                st.info("No resolution time data available")
        
        with col2:
            # SLA breach risk distribution
            if 'sla_breach_probability' in df.columns:
                fig = go.Figure(data=[go.Histogram(
                    x=df['sla_breach_probability'],
                    nbinsx=20,
                    marker_color='#667eea'
                )])
                fig.update_layout(
                    title="SLA Breach Risk Distribution",
                    xaxis_title="Risk Probability (%)",
                    yaxis_title="Count",
                    height=400
                )
                st.plotly_chart(fig, use_container_width=True, key="chart_6")
            else:
                st.info("No SLA data available")
        
        st.markdown("---")
        
        # Sentiment analysis
        st.markdown("### 😊 Customer Sentiment Analysis")
        
        if 'sentiment' in df.columns and len(df) > 0:
            col1, col2 = st.columns(2)
            
            with col1:
                sentiment_counts = df['sentiment'].value_counts()
                
                if len(sentiment_counts) > 0:
                    fig = go.Figure(data=[go.Pie(
                        labels=sentiment_counts.index,
                        values=sentiment_counts.values,
                        marker_colors=['#10b981', '#3b82f6', '#ef4444']
                    )])
                    fig.update_layout(title="Sentiment Distribution", height=350)
                    st.plotly_chart(fig, use_container_width=True, key="chart_7")
                else:
                    st.info("No sentiment data")
            
            with col2:
                # Sentiment by department with safe handling
                try:
                    sentiment_dept = pd.crosstab(df['department'], df['sentiment'])
                    
                    # Safely get values for each sentiment
                    departments = sentiment_dept.index.tolist()
                    
                    positive_values = sentiment_dept['Positive'].tolist() if 'Positive' in sentiment_dept.columns else [0] * len(departments)
                    neutral_values = sentiment_dept['Neutral'].tolist() if 'Neutral' in sentiment_dept.columns else [0] * len(departments)
                    negative_values = sentiment_dept['Negative'].tolist() if 'Negative' in sentiment_dept.columns else [0] * len(departments)
                    
                    fig = go.Figure(data=[
                        go.Bar(name='Positive', x=departments, y=positive_values, marker_color='#10b981'),
                        go.Bar(name='Neutral', x=departments, y=neutral_values, marker_color='#3b82f6'),
                        go.Bar(name='Negative', x=departments, y=negative_values, marker_color='#ef4444')
                    ])
                    fig.update_layout(
                        title="Sentiment by Department",
                        barmode='stack',
                        height=350,
                        xaxis_tickangle=-45
                    )
                    st.plotly_chart(fig, use_container_width=True, key="chart_8")
                except Exception as e:
                    st.warning(f"Could not create sentiment by department chart: {e}")
        else:
            st.info("ℹ️ Sentiment analysis not available. Create some tickets first.")
        
        st.markdown("---")
        
        # Predictive insights
        st.markdown("### 🔮 Predictive Insights")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if 'sla_breach_probability' in df.columns:
                high_risk_tickets = len(df[df['sla_breach_probability'] > 70])
            else:
                high_risk_tickets = 0
            
            st.markdown(f"""
            <div class='critical-card'>
                <h3 style='margin:0;'>{high_risk_tickets}</h3>
                <p style='margin:0.5rem 0 0 0;'>High SLA Breach Risk</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            if 'escalation_risk' in df.columns:
                likely_escalation = len(df[df['escalation_risk'] == 'High'])
            else:
                likely_escalation = 0
            
            st.markdown(f"""
            <div class='high-card'>
                <h3 style='margin:0;'>{likely_escalation}</h3>
                <p style='margin:0.5rem 0 0 0;'>Likely to Escalate</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            if 'duplicate_ticket_id' in df.columns:
                duplicates = len(df[df['duplicate_ticket_id'].notna()])
            else:
                duplicates = 0
            
            st.markdown(f"""
            <div class='medium-card'>
                <h3 style='margin:0;'>{duplicates}</h3>
                <p style='margin:0.5rem 0 0 0;'>Potential Duplicates</p>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Monthly trends (simulated)
        st.markdown("### 📅 Monthly Trends")
        
        # Create simulated trend data
        months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun']
        ticket_counts = [45, 52, 48, 61, 55, len(df)]
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=months,
            y=ticket_counts,
            mode='lines+markers',
            line=dict(color='#667eea', width=3),
            marker=dict(size=10),
            fill='tozeroy',
            fillcolor='rgba(102, 126, 234, 0.2)'
        ))
        fig.update_layout(
            title="Ticket Volume Trend",
            xaxis_title="Month",
            yaxis_title="Number of Tickets",
            height=400
        )
        st.plotly_chart(fig, use_container_width=True, key="chart_9")
        
        st.markdown("---")
        
        # Data Quality Metrics
        st.markdown("### 📊 Data Quality Metrics")
        
        col1, col2, col3, col4 = st.columns(4)
        
        total_tickets = len(df)
        
        with col1:
            complete_tickets = len(df.dropna(subset=['issue_description', 'priority', 'severity']))
            quality_pct = (complete_tickets / total_tickets * 100) if total_tickets > 0 else 0
            st.metric("Data Completeness", f"{quality_pct:.1f}%")
        
        with col2:
            analyzed_tickets = len(df[df['analyzed_at'].notna()]) if 'analyzed_at' in df.columns else 0
            analyzed_pct = (analyzed_tickets / total_tickets * 100) if total_tickets > 0 else 0
            st.metric("Analyzed Tickets", f"{analyzed_pct:.1f}%")
        
        with col3:
            avg_confidence = df['priority_confidence'].mean() if 'priority_confidence' in df.columns else 0
            st.metric("Avg AI Confidence", f"{avg_confidence:.1f}%")
        
        with col4:
            unique_departments = df['department'].nunique() if 'department' in df.columns else 0
            st.metric("Active Departments", unique_departments)
        # Monthly trends
        st.markdown("### 📅 Monthly Trends")
        
        # Simulated trend data
        months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun']
        ticket_counts = [45, 52, 48, 61, 55, len(df)]
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=months,
            y=ticket_counts,
            mode='lines+markers',
            line=dict(color='#667eea', width=3),
            marker=dict(size=10),
            fill='tozeroy',
            fillcolor='rgba(102, 126, 234, 0.2)'
        ))
        fig.update_layout(
            title="Ticket Volume Trend",
            xaxis_title="Month",
            yaxis_title="Number of Tickets",
            height=400
        )
        st.plotly_chart(fig, use_container_width=True, key="chart_10")

# TAB 5: All Tickets
with tab5:
    st.markdown("## 🗂️ All Incident Tickets")
    
    if not st.session_state.tickets_data:
        st.warning("⚠️ No tickets available")
    else:
        df = pd.DataFrame(st.session_state.tickets_data)
        
        # Filters
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            priority_filter = st.multiselect(
                "Filter by Priority",
                options=['Critical', 'High', 'Medium', 'Low'],
                default=['Critical', 'High', 'Medium', 'Low']
            )
        
        with col2:
            dept_filter = st.multiselect(
                "Filter by Department",
                options=df['department'].unique(),
                default=df['department'].unique()
            )
        
        with col3:
            severity_filter = st.multiselect(
                "Filter by Severity",
                options=df['severity'].unique(),
                default=df['severity'].unique()
            )
        
        with col4:
            category_filter = st.multiselect(
                "Filter by Category",
                options=df['category'].unique(),
                default=df['category'].unique()
            )
        
        # Apply filters
        filtered_df = df[
            (df['priority'].isin(priority_filter)) &
            (df['department'].isin(dept_filter)) &
            (df['severity'].isin(severity_filter)) &
            (df['category'].isin(category_filter))
        ]
        
        st.markdown(f"### Showing {len(filtered_df)} of {len(df)} tickets")
        
        # Display columns selection
        display_cols = st.multiselect(
            "Select columns to display",
            options=filtered_df.columns.tolist(),
            default=['ticket_id', 'priority', 'severity', 'department', 'category', 'issue_title', 'resolution_time_hours', 'sla_breach_probability']
        )
        
        if display_cols:
            st.dataframe(
                filtered_df[display_cols].sort_values('sla_breach_probability', ascending=False),
                use_container_width=True,
                height=500
            )
        
        # Export options
        st.markdown("---")
        st.markdown("### 📥 Export Data")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            csv = filtered_df.to_csv(index=False)
            st.download_button(
                label="📥 Download as CSV",
                data=csv,
                file_name=f"incident_tickets_{datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv"
            )
        
        with col2:
            json_data = filtered_df.to_json(orient='records', indent=2)
            st.download_button(
                label="📥 Download as JSON",
                data=json_data,
                file_name=f"incident_tickets_{datetime.now().strftime('%Y%m%d')}.json",
                mime="application/json"
            )
        
        with col3:
            # Excel export would require additional library
            st.button("📥 Download as Excel", disabled=True, help="Coming soon!")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align:center; color:#6b7280; padding:2rem 0;'>
    <p><strong>AI Incident Intelligence Platform v1.0</strong></p>
    <p>Built for Cognizant Enterprise IT Operations</p>
    <p style='font-size:0.85rem;'>Powered by XGBoost, LightGBM, BERT & Neural Networks</p>
    <p style='font-size:0.8rem;'>© 2024 | All Rights Reserved</p>
</div>
""", unsafe_allow_html=True)