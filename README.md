# 🤖 Autonomous Cold Email & Inbound Replier Agent

An enterprise-grade autonomous email assistant built with **CrewAI**, **Streamlit**, and powered by high-performance LLMs (Groq/Gemini). This application streamlines corporate outbound outreach and automates inbound email triage and response generation based on a structured company knowledge base.

## 🚀 Features
- **Dynamic Context Parsing:** Takes your company name, role, and offerings to craft tailored pitch assets.
- **Multi-Agent Orchestration:** Utilizes CrewAI sequential workflows to separate analysis (Triage Officer) from writing (Business Correspondent).
- **Interactive UI:** A production-ready Streamlit frontend to monitor incoming server queues and approve drafts.

## 📁 Project Structure
- `onee.py`: Main Streamlit app containing UI layouts and process controllers.
- `crew_email.py`: Core CrewAI execution logic defining agents, tasks, and configurations.
- `requirements.txt`: Python package dependencies.
- `.gitignore`: Secures environment keys (`.env`) and session cache from going public.

## 🛠️ Setup Instructions
1. Clone this repository.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt