# Physics Agent - Complete Project Guide

## Table of Contents
1. [Project Overview](#project-overview)
2. [Setup and Installation](#setup-and-installation)
3. [Data Pipeline](#data-pipeline)
4. [Agentic AI System](#agentic-ai-system)
5. [Running the Application](#running-the-application)
6. [API Documentation](#api-documentation)
7. [Maintenance](#maintenance)
8. [Troubleshooting](#troubleshooting)

## Project Overview
This project implements a Physics Agent that can process and analyze physics research papers using agentic AI. The system includes data collection, processing, and an interactive interface for querying the knowledge base.

## Setup and Installation

### Prerequisites
- Python 3.8+
- pip (Python package manager)
- Git

### Installation
```bash
# Clone the repository
git clone <repository-url>
cd PhysicsAgent

# Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: .\venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Environment Variables
Create a `.env` file in the project root with the following variables:
```
OPENAI_API_KEY=your_openai_api_key
ARXIV_MAX_RESULTS=100
DATA_DIR=./data
```

## Data Pipeline

### 1. Data Collection
To fetch papers from arXiv:
```bash
python -m app.arxive_ingest --query "cat:hep-th" --max-results 100
```

### 2. Data Processing
Process the downloaded papers:
```bash
# Build knowledge base
python -m app.build_kb

# Or use the full processing pipeline
python -m app.build_full_kb
```

## Agentic AI System

The agent uses a combination of retrieval-augmented generation and custom tools to answer physics-related questions.

### Components
- **Vector Store**: Stores document embeddings for semantic search
- **LLM**: Processes queries and generates responses
- **Tools**: Custom tools for specific physics-related tasks

## Running the Application

### Web Interface
Start the web interface:
```bash
python -m app.agent_gui
```
Then open `http://localhost:8501` in your browser.

### Command Line Interface
```bash
python -m app.agent "Your physics question here"
```

## API Documentation

### Endpoints
- `POST /api/query` - Submit a query to the agent
  - Request body: `{"query": "Your question"}`
  - Response: `{"response": "Answer to your question"}`

### Example Usage
```python
import requests

response = requests.post(
    "http://localhost:8000/api/query",
    json={"query": "Explain quantum entanglement in simple terms"}
)
print(response.json())
```

## Maintenance

### Updating the Knowledge Base
1. Run the data collection script with new queries
2. Rebuild the knowledge base
3. Restart the application

### Monitoring
Check the logs in `logs/app.log` for any issues or monitoring needs.

## Troubleshooting

### Common Issues
1. **Missing Dependencies**
   - Run `pip install -r requirements.txt`

2. **API Key Not Found**
   - Ensure `.env` file exists with valid API keys

3. **Vector Store Errors**
   - Try rebuilding the knowledge base
   - Check disk space and permissions

### Getting Help
For additional support, please open an issue in the project repository.

---
*Last updated: December 2025*
