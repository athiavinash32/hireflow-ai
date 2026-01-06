
# 🎯 HireFlow – AI-Powered Resume Matching System

HireFlow is an AI-powered recruitment assistant that uses **Retrieval-Augmented Generation (RAG)**, **Vector Databases**, and **LLMs** to intelligently match resumes with job descriptions.

The system supports both **CLI-based execution** and a **Streamlit web interface**.

---

## 🚀 Features

- Parse and clean resumes (PDF)
- Chunk and embed resumes into a vector database (Pinecone)
- Perform semantic & hybrid search using Job Descriptions
- Re-rank candidates using LLM-based reasoning
- Generate structured candidate summaries
- Interactive Streamlit UI for recruiters

---

## 🧑‍💻 Tech Stack

### Core
- **Python 3.11 (MANDATORY)**
- LangChain
- Google Gemini / LLM APIs
- Sentence Transformers

### Vector & Search
- Pinecone (Vector DB)
- Dense Embeddings
- Hybrid Search (Dense + Sparse)

### Backend & Utilities
- Pydantic
- PyPDF
- NumPy
- Logging

### Frontend
- Streamlit

---

## ⚠️ Python Version Requirement

> **Python 3.11 is mandatory**
>
> Other Python versions (3.10, 3.12, 3.13) are **NOT compatible** with the libraries used in this project.

---

## 🛠️ Project Setup

### 1️⃣ Clone the Repository
```bash
git clone <your-repo-url>
cd Hireflow_RAG
```

### 2️⃣ Create Virtual Environment (Python 3.11)
```bash
python3.11 -m venv venv
```

Activate:

**Windows**
```bash
venv\Scripts\activate
```

**Linux / macOS**
```bash
source venv/bin/activate
```

### 3️⃣ Install Dependencies
```bash
pip install -r requirements.txt
```

### 4️⃣ Environment Variables
Create a `.env` file:
```env
GOOGLE_API_KEY=your_key
PINECONE_API_KEY=your_key
PINECONE_INDEX_NAME=hireflow-index
```

---

## ▶️ Running the Project

### 🔹 Option 1: CLI Mode
```bash
python main.py
```

This will:
- Load resumes
- Embed and store them in Pinecone
- Perform JD-based semantic search
- Rank and summarize candidates

#### 📥 Ingest & Search Options (CLI)

You can control ingestion and search behavior using CLI flags:

**1️⃣ Ingest a single resume file**
```bash
python main.py --file data\resumes\1_Aarav_Shah.pdf
```
- Parses and ingests only the specified resume
- Generates embeddings and stores them in Pinecone

**2️⃣ Search using a Job Description (JD)**
```bash
python main.py -s data\jds\2_frontend.json
```
- Loads the given JD JSON
- Performs semantic + hybrid search over already-ingested resumes
- Ranks and summarizes matching candidates

**3️⃣ Ingest all resumes**
```bash
python main.py --all
```
- Ingests all resumes from the configured resumes directory
- Useful for first-time or full re-indexing

---

### 🔹 Option 2: Streamlit Web App
```bash
streamlit run web/app.py
```

Access UI at:
```
http://localhost:8501
```

---

## 🧩 What Users Can Do

### Recruiters / Users can:
- Upload resumes (PDF)
- Input job descriptions
- Perform semantic resume search
- View ranked candidates
- See strengths, gaps, and recommendations
- Compare candidates interactively

---

## 📂 Project Structure (High-Level)

```
Hireflow_RAG/
├── core/           # Core logic (ingestion, search, rerank)
├── utils/          # Logging & helpers
├── data/           # Resume storage
├── web/            # Streamlit UI
│   └── app.py
├── main.py         # CLI entry point
├── requirements.txt
└── README.md
```

---

## 🧠 Architecture Overview

- **Ingestion Layer** → Resume Parsing & Chunking
- **Embedding Layer** → Sentence Transformers
- **Vector Store** → Pinecone
- **Search Layer** → Hybrid Semantic Search
- **LLM Layer** → Candidate Evaluation & Reranking
- **UI Layer** → Streamlit

---

## 🧪 Notes

- Make sure Pinecone index dimension matches embedding model
- Always activate the correct virtual environment
- Use `.gitignore` to avoid committing secrets

---

## 📌 Future Enhancements

- Multi-JD comparison against the same resume pool
- Candidate-to-candidate comparison view
- Resume feedback and improvement suggestions
- PDF/CSV export of ranked results
- Search filters (experience, location, skills)
- Resume deduplication and versioning
- Incremental indexing (ingest only new/changed resumes)
- Authentication and role-based access for recruiters
- Search result explainability (why a candidate ranked higher)
- Caching embeddings to reduce re-ingestion cost

---

## 👤 Author

**Avinash**  
AI & Full-Stack Engineer  

---
