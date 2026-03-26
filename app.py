import streamlit as st
import pdfplumber
from sentence_transformers import SentenceTransformer, util
from openai import OpenAI
import os

st.set_page_config(page_title="AI Resume Analyzer", layout="wide")

st.markdown(
    "<h1 style='text-align: center;'>🤖 AI Resume Analyzer</h1>",
    unsafe_allow_html=True
)

st.divider()

skills_db = [
    "python","sql","excel","power bi","tableau",
    "pandas","numpy","data analysis","data cleaning",
    "machine learning","statistics","deep learning",
    "nlp","dashboard","visualization","eda"
]

# -------- SESSION STATE --------
if "matched_skills" not in st.session_state:
    st.session_state.matched_skills = []

if "missing_skills" not in st.session_state:
    st.session_state.missing_skills = []

# -------- LOAD MODEL --------
@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

model = load_model()

# -------- FILE UPLOAD --------
uploaded_file = st.file_uploader("Upload your Resume (PDF)", type=["pdf"])

if uploaded_file:

    resume_text = ""

    with pdfplumber.open(uploaded_file) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                resume_text += text

    st.success("Resume uploaded successfully")

    with st.container():

        st.subheader("📊 AI Job Matching")

        job_desc = st.text_area("Paste Job Description")

        if st.button("Check AI Match"):

            if job_desc.strip() == "":
                st.warning("Please paste job description")
            else:

                resume_lower = resume_text.lower()
                jd_lower = job_desc.lower()

                resume_skills = [s for s in skills_db if s in resume_lower]
                jd_skills = [s for s in skills_db if s in jd_lower]

                st.session_state.matched_skills = list(set(resume_skills) & set(jd_skills))
                st.session_state.missing_skills = list(set(jd_skills) - set(resume_skills))

                res_emb = model.encode(resume_text, convert_to_tensor=True)
                jd_emb = model.encode(job_desc, convert_to_tensor=True)

                similarity = util.cos_sim(res_emb, jd_emb)
                match_score = float(similarity[0][0]) * 100

                col1, col2 = st.columns(2)

                with col1:
                    st.metric("AI Match Score", f"{match_score:.2f}%")
                    st.progress(match_score / 100)

                with col2:
                    st.metric("Matched Skills", len(st.session_state.matched_skills))
                    st.metric("Missing Skills", len(st.session_state.missing_skills))

    # -------- SHOW SKILL GAP --------
    with st.container():

        st.subheader("🧠 Skill Gap Analysis")
        if st.session_state.matched_skills:

            c1, c2 = st.columns(2)

            with c1:
                st.markdown("### ✅ Matched Skills")
                for skill in st.session_state.matched_skills:
                    st.success(skill)

            with c2:
                st.markdown("### ❌ Missing Skills")
                for skill in st.session_state.missing_skills:
                    st.error(skill)

    # -------- AI SUGGESTIONS --------
    with st.container():
        st.subheader("💡 AI Resume Suggestions")
        if st.session_state.matched_skills:
            if st.button("Get AI Suggestions"):

                if not st.session_state.missing_skills:
                    st.warning("⚠️ Please run AI Match first")
                else:

                    HF_TOKEN = os.getenv("HF_TOKEN")

                    if not HF_TOKEN:
                        st.error("HF_TOKEN not found. Set environment variable.")
                    else:

                        client = OpenAI(
                            base_url="https://router.huggingface.co/v1",
                            api_key=HF_TOKEN,
                        )

                        prompt = f"""
                        Resume skills: {st.session_state.matched_skills}
                        Missing skills: {st.session_state.missing_skills}

                        Give detailed suggestions to improve resume for Data Analyst role.
                        Suggest projects, tools and resume improvements.
                        """

                        with st.spinner("🤖 AI is generating suggestions..."):

                            try:
                                completion = client.chat.completions.create(
                                    model="openai/gpt-oss-120b:groq",
                                    messages=[
                                        {"role": "user", "content": prompt}
                                    ],
                                )

                                st.success("AI Suggestions")
                                st.write(completion.choices[0].message.content)

                            except Exception as e:
                                st.error(f"AI Error: {e}")

    # -------- RESUME STRUCTURE ANALYSIS --------
    with st.container():
        st.subheader("📄 Resume ATS Analysis")
        if st.button("Analyze Resume"):

            score = 0
            text_lower = resume_text.lower()

            if "project" in text_lower:
                st.success("Projects section found")
                score += 20
            else:
                st.error("Add Projects section")

            if "skill" in text_lower:
                st.success("Skills section found")
                score += 20
            else:
                st.error("Add Skills section")

            if "experience" in text_lower:
                st.success("Experience section found")
                score += 20
            else:
                st.error("Add Experience")

            if "education" in text_lower:
                st.success("Education section found")
                score += 20
            else:
                st.error("Add Education")

            if "intern" in text_lower:
                st.success("Internship mentioned")
                score += 20
            else:
                st.warning("Try adding Internship")

            st.subheader(f"Resume ATS Score: {score}/100")
