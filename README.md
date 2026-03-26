# 🤖 AI Resume Analyzer

An AI-powered web application that evaluates resumes against job descriptions and provides intelligent feedback to improve job readiness.

🔗 **Live App:**  
https://resumeanalyzer-fpmfbkh32pqptnuzthmvwz.streamlit.app/

---

## 🚀 Features

- 📄 Upload resume in PDF format
- 🧠 Semantic job matching using SentenceTransformers embeddings
- 📊 AI Match Score with interactive dashboard metrics
- ✅ Skill gap detection (Matched vs Missing Skills)
- 💡 AI-generated resume improvement suggestions using LLM
- 📈 Resume ATS structure scoring
- 🌐 Deployed live using Streamlit Cloud

---

## 🧠 How It Works

1. Resume text is extracted from uploaded PDF.
2. Resume and job description are converted into vector embeddings.
3. Cosine similarity is used to calculate semantic match score.
4. Skill database comparison identifies missing skills.
5. LLM generates personalized resume improvement suggestions.
6. ATS scoring evaluates resume structure quality.

---

## 🛠️ Tech Stack

- Python
- Streamlit
- SentenceTransformers
- HuggingFace Inference API
- pdfplumber
- Torch

---

## ⚙️ Installation (Run Locally)

```bash
git clone https://github.com/vinayak-km/resume_analyzer.git
cd resume_analyzer
pip install -r requirements.txt
streamlit run app.py
