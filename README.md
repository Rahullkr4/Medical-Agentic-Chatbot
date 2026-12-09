# 🩺 Medical Agentic Chatbot

[Live demo on Render](https://medical-agentic-chatbot-f1fk.onrender.com/). The site opens publicly; sending a message requires a private demo access token. On your own device, open **API access**, enter your token, and click **Remember this browser** to stay signed in for 30 days. **Forget this browser** signs out of this device.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-Agentic_AI-1C3C3C?style=for-the-badge)
![Pinecone](https://img.shields.io/badge/Pinecone-Vector_Database-000000?style=for-the-badge)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![License](https://img.shields.io/badge/License-Apache_2.0-orange?style=for-the-badge)

An educational AI-powered medical information assistant that
combines Agentic AI, Retrieval-Augmented Generation (RAG),
vector search, and multimodal capabilities using LangGraph,
Groq, Pinecone, and FastAPI.

---

## 📌 Project Overview

The Medical Agentic Chatbot explores how Large Language Models
can be combined with external knowledge sources to generate
context-aware medical information.

The system retrieves relevant information from a user-supplied
medical reference document using semantic search and vector
embeddings. When relevant document context is unavailable,
the workflow can use Tavily web search as an external
information retrieval mechanism.

The web interface supports speech-to-text and optional image observations.

> This project is intended for educational and research purposes
> only. It is not a clinically validated diagnostic system or
> a substitute for professional medical advice.

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    A[User Input] --> B[LangGraph Workflow]
    B --> C[Pinecone Vector Retrieval]
    C --> D{Relevant Context Available?}
    D -->|Yes| E[Retrieved Document Context]
    D -->|No| F[Tavily Web Search if Configured]
    E --> G[LLM Response Generation]
    F --> G
    G --> H[Educational Medical Response]
    H --> I[FastAPI Web Interface]
```

### Knowledge Ingestion Pipeline

```mermaid
flowchart LR
    A[Medical Reference PDF] --> B[Text Extraction]
    B --> C[Text Chunking]
    C --> D[Pinecone Inference Embeddings]
    D --> E[Pinecone Vector Database]
```

---

## ✨ Key Features

- Agentic AI workflow using LangGraph
- Retrieval-Augmented Generation (RAG)
- Semantic search and vector-based retrieval
- Medical reference document processing
- Pinecone Inference embeddings
- Pinecone vector database integration
- Conditional routing for knowledge retrieval
- Optional Tavily web search fallback
- Context-aware LLM response generation
- Multimodal image observations
- Speech-to-text using Whisper
- Interactive browser-based interface
- FastAPI backend and API documentation

---

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Generative AI | Groq (`openai/gpt-oss-20b` by default) |
| Agentic AI Framework | LangGraph |
| Knowledge Retrieval | Retrieval-Augmented Generation (RAG) |
| Vector Database | Pinecone |
| Embedding Model | multilingual-e5-large |
| Search Integration | Tavily API |
| Backend Framework | FastAPI |
| Multimodal AI | Optional image observations and Whisper transcription |
| API Integration | REST APIs |
| Frontend | HTML, CSS, JavaScript |
| Version Control | Git, GitHub |

---

## 🧠 How It Works

### 1. Document Processing

A user-supplied medical reference PDF is processed to extract
readable text and divide it into smaller chunks.

### 2. Vector Embeddings

The extracted text chunks are converted into numerical
representations using Pinecone Inference.

### 3. Knowledge Storage

The generated embeddings are stored in a Pinecone vector
database for efficient semantic retrieval.

### 4. Agentic Retrieval

LangGraph coordinates the retrieval workflow and determines
whether relevant information is available in the knowledge base.

### 5. External Search

If sufficient document context is unavailable, the system
can use Tavily to retrieve additional information from the web,
provided that a Tavily API key is configured.

### 6. Response Generation

The LLM generates an educational response using the available
context and the user's query.

### 7. Multimodal Interaction

The application supports speech input and optional image observations.
Server-side text-to-speech is disabled.

---

## 📂 Project Structure

```text
Medical-Agentic-Chatbot/
│
├── app/
│   ├── config.py          # Environment configuration
│   ├── knowledge.py       # Pinecone vector retrieval
│   ├── agent.py           # LangGraph agentic workflow
│   └── main.py            # FastAPI application
│
├── data/
│   └── Medical_book.pdf   # User-supplied reference PDF
│
├── templates/
│   └── index.html         # Web interface
│
├── static/
│   ├── app.js             # Frontend functionality
│   └── style.css          # UI styling
│
├── ingest.py              # Document ingestion pipeline
├── requirements.txt       # Project dependencies
├── README.md              # Project documentation
└── LICENSE                # Apache 2.0 License
```

The reference PDF is not included in this repository.
Create the data directory and supply a lawfully obtained
reference document before running the ingestion pipeline.

---

## ⚙️ Installation & Setup

### Prerequisites

- Python 3.11 or 3.12
- Git
- Groq API key
- Pinecone API Key
- Tavily API Key (optional)
- Internet connection
- Lawfully obtained reference PDF

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/Rahullkr4/Medical-Agentic-Chatbot.git

cd Medical-Agentic-Chatbot
```

### 2️⃣ Create a Virtual Environment

Using Conda:

```bash
conda create -n medical-agent python=3.11 -y

conda activate medical-agent
```

Alternatively:

```bash
python -m venv .venv
```

For Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

For macOS/Linux:

```bash
source .venv/bin/activate
```

### 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

### 4️⃣ Configure Environment Variables

Copy [`.env.example`](.env.example) to `.env` in the project root.
Set `GROQ_API_KEY` and `PINECONE_API_KEY`; `TAVILY_API_KEY` is optional.
`PINECONE_INDEX` should point to your compatible index.

Never expose or commit API credentials to GitHub.

### 5️⃣ Prepare the Knowledge Base

For a quick demo with non-patient sample data, run:

```bash
python ingest.py --pdf docs/demo-reference.pdf
```

To use your own source instead:

Create a `data` directory and place your lawfully obtained
medical reference PDF inside it.

```text
data/Medical_book.pdf
```

Run the ingestion pipeline:

```bash
python ingest.py --pdf data/Medical_book.pdf
```

The ingestion process extracts text, creates embeddings,
and stores them in a Pinecone serverless index.

The default embedding model is `text-embedding-3-small`,
which uses 1024-dimensional vectors. Check that your existing Pinecone
index uses 1024 dimensions and the cosine metric before ingesting.

Embedding generation may incur API charges.

### 6️⃣ Run the Application

```bash
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Open the application in your browser:

```text
http://127.0.0.1:8000
```

---

## 🔌 API Access

| Endpoint | Description |
|---|---|
| `/` | Interactive web interface |
| `/docs` | FastAPI interactive API documentation |
| `/api/health` | Application configuration and health check |

FastAPI documentation is available at:

```text
http://127.0.0.1:8000/docs
```

---

## 🎙️ Multimodal AI Capabilities

| Capability | Description |
|---|---|
| Text Interaction | Accepts natural language queries |
| Image Observations | Available when `GROQ_VISION_MODEL` is configured |
| Speech-to-Text | Converts spoken input into text using Whisper |
| Knowledge Retrieval | Retrieves relevant document context |

Image observations are educational and cannot confirm
or rule out medical conditions.

---

## 💡 Potential Applications

- Educational medical information assistants
- Medical reference document exploration
- AI-powered knowledge retrieval
- Conversational document search
- Multimodal educational assistants
- Research-oriented RAG applications
- Agentic knowledge retrieval workflows

---

## 📚 Learning Objectives

This portfolio project focuses on understanding:

- Generative AI and Large Language Models
- Agentic AI workflow orchestration
- Retrieval-Augmented Generation (RAG)
- LangGraph and conditional routing
- Vector embeddings and semantic search
- Vector database integration
- Document processing and text chunking
- Prompt engineering and context grounding
- Multimodal AI fundamentals
- REST APIs and FastAPI backend development
- Intelligent information retrieval

---

## 🚀 Future Enhancements

- Integration with current, authoritative medical references
- Improved retrieval accuracy and response evaluation
- Secure conversation history
- Support for additional LLM providers
- Improved document citation mechanisms
- User authentication and access management
- Enhanced user interface
- Automated testing and monitoring
- Privacy-preserving data management
- Secure cloud deployment

These are proposed enhancements, not currently verified
application features.

---

## 🔧 Troubleshooting

| Issue | Suggested Solution |
|---|---|
| Application not connecting | Check the backend terminal and `/api/health` |
| API authentication error | Verify API credentials and optional API token |
| Pinecone retrieval failure | Check index configuration and embedding dimensions |
| No knowledge base results | Run the document ingestion pipeline |
| Camera or microphone unavailable | Check browser permissions and localhost or HTTPS |
| Tavily search unavailable | Verify the Tavily API key |
| Backend error | Inspect terminal logs and API service availability |

---

## 🔐 Security & Privacy

- Store API credentials in environment variables.
- Never commit the `.env` file to GitHub.
- Do not upload or process identifiable patient information.
- Rotate accidentally exposed API credentials.
- Use HTTPS and secure authentication for hosted deployments.
- Add request throttling, upload validation, and monitoring
  before exposing the application publicly.
- Obtain appropriate privacy, security, clinical, and legal
  reviews before considering real-world medical use.

---

## ⚠️ Medical Disclaimer

This project is an educational AI reference implementation.

It is not a medical device, clinically validated diagnostic
system, or HIPAA-compliant healthcare application.

The historical medical reference material may contain outdated
information. AI-generated responses may also be inaccurate,
incomplete, or misleading.

The application must not be used for medical diagnosis,
treatment decisions, or emergency medical assistance.

Always consult a qualified healthcare professional for
medical concerns.

---

## 📖 Project Attribution

This is a tutorial-based portfolio learning project adapted from
[DSwithBappy's original repository](https://github.com/entbappy/Medical-Agentic-Chatbot).

The application code is reproduced under the Apache License 2.0,
with documentation customized for this learning portfolio.

The original reference PDF, architecture image, and pre-existing
SQLite memory files are not included.

The web app is deployed on Render. Its health endpoint and token protection were verified, and the deployed chatbot returned an answer in an authenticated test.

---

## 📄 License

This project is licensed under the Apache License 2.0.

See the [LICENSE](LICENSE) file for more information.

---

## 👨‍💻 About Me

Hi there! I'm **Rahul Kumar Lohra**, a Production Engineering
undergraduate at the **National Institute of Technology, Agartala**,
and an aspiring AI Engineer, Data Analyst, and Data Engineer.

I am passionate about Artificial Intelligence, Generative AI,
Agentic AI, intelligent automation, and data-driven technologies.

### 💻 Technical Interests

- Artificial Intelligence & Generative AI
- Agentic AI & Multi-Agent Systems
- Large Language Models (LLMs)
- Retrieval-Augmented Generation (RAG)
- Python & SQL
- Data Analytics & Data Engineering
- Vector Databases & Semantic Search
- Intelligent Automation

I am currently focused on strengthening my technical skills,
exploring modern AI technologies, and building practical
portfolio projects.

### 🔗 Connect With Me

[![GitHub](https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/Rahullkr4)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/rahul-kumar-103bb62a7/)
[![Instagram](https://img.shields.io/badge/Instagram-E4405F?style=for-the-badge&logo=instagram&logoColor=white)](https://www.instagram.com/rahul_kr_3/)

---

<div align="center">

### ⭐ Support This Project

If you find this project interesting or useful, consider giving
it a star on GitHub!

**Keep Learning | Keep Building | Keep Innovating**

</div>
