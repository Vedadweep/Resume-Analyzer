import streamlit as st
import re
import nltk
from pdfminer.high_level import extract_text
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import plotly.express as px

nltk.download("stopwords")

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="AI Resume Analyzer",
    page_icon="📄",
    layout="wide"
)

st.markdown(
    "<h1 style='text-align:center;'>📄 AI Resume Analyzer</h1>",
    unsafe_allow_html=True
)
st.markdown(
    "<p style='text-align:center;color:gray;'>ATS-style resume analysis using NLP</p>",
    unsafe_allow_html=True
)

# ---------------- SKILL DATABASE ----------------
SKILL_DB = {
    "Programming Languages": [
        "python", "java", "c", "c++", "javascript", "go", "sql"
    ],
    "Machine Learning / AI": [
        "machine learning", "deep learning", "neural networks",
        "nlp", "computer vision", "tensorflow", "pytorch",
        "scikit-learn"
    ],
    "Data Science": [
        "pandas", "numpy", "matplotlib", "seaborn",
        "statistics", "data analysis", "data visualization"
    ],
    "Web Development": [
        "html", "css", "javascript", "react", "node",
        "django", "flask"
    ],
    "Databases": [
        "mysql", "postgresql", "mongodb", "sqlite"
    ],
    "Tools & Platforms": [
        "git", "github", "docker", "linux", "aws"
    ]
}

ROLE_SKILLS = {
    "Data Scientist": [
        "python", "machine learning", "pandas",
        "numpy", "statistics", "scikit-learn"
    ],
    "ML Engineer": [
        "python", "tensorflow", "pytorch", "deep learning"
    ],
    "Web Developer": [
        "html", "css", "javascript", "react", "django"
    ],
    "Backend Developer": [
        "python", "flask", "django", "sql", "api"
    ]
}

# ---------------- HELPER FUNCTIONS ----------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z ]", " ", text)
    return text

def extract_skills(text, skill_db):
    extracted = {}
    for category, skills in skill_db.items():
        found = []
        for skill in skills:
            if skill in text:
                found.append(skill)
        if found:
            extracted[category] = list(set(found))
    return extracted

def resume_score(skill_dict):
    skill_count = sum(len(v) for v in skill_dict.values())
    score = 0

    if skill_count >= 15:
        score += 40
    elif skill_count >= 8:
        score += 30
    else:
        score += 20

    score += min(skill_count * 2, 40)
    return min(score, 100)

def predict_role(skills):
    flat_skills = [s for v in skills.values() for s in v]
    role_score = {}

    for role, role_skills in ROLE_SKILLS.items():
        role_score[role] = len(set(flat_skills) & set(role_skills))

    return max(role_score, key=role_score.get)

# ---------------- MAIN UI ----------------
uploaded_file = st.file_uploader("📤 Upload Resume (PDF)", type="pdf")

job_description = st.text_area(
    "📝 Paste Job Description (optional)",
    placeholder="Paste job description here to calculate ATS match..."
)

if uploaded_file:
    with open("uploads/temp.pdf", "wb") as f:
        f.write(uploaded_file.read())

    resume_text = extract_text("uploads/temp.pdf")
    resume_clean = clean_text(resume_text)

    # -------- SKILL EXTRACTION --------
    skills = extract_skills(resume_clean, SKILL_DB)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🧠 Extracted Skills")
        if skills:
            for category, items in skills.items():
                st.markdown(f"**{category}:** {', '.join(items)}")
        else:
            st.warning("No skills detected")

        score = resume_score(skills)
        st.subheader("📊 Resume Strength Score")
        st.progress(score)
        st.success(f"Score: {score}/100")

    with col2:
        st.subheader("📈 Skill Distribution")
        chart_data = {
            category: len(items)
            for category, items in skills.items()
        }
        if chart_data:
            fig = px.bar(
                x=list(chart_data.keys()),
                y=list(chart_data.values()),
                labels={"x": "Skill Category", "y": "Count"},
            )
            st.plotly_chart(fig, use_container_width=True)

    # -------- ROLE PREDICTION --------
    role = predict_role(skills)
    st.success(f"🎯 Suggested Role: **{role}**")

    missing_skills = list(
        set(ROLE_SKILLS[role]) -
        set([s for v in skills.values() for s in v])
    )

    st.subheader("❌ Recommended Skills to Learn")
    st.write(missing_skills if missing_skills else "You already match this role well!")

    # -------- ATS MATCHING --------
    if job_description.strip():
        jd_clean = clean_text(job_description)

        vectorizer = TfidfVectorizer(stop_words=stopwords.words("english"))
        vectors = vectorizer.fit_transform([resume_clean, jd_clean])
        match_score = cosine_similarity(vectors[0:1], vectors[1:2])[0][0] * 100

        st.subheader("📌 ATS Resume Match Score")
        st.progress(int(match_score))
        st.success(f"ATS Match: {match_score:.2f}%")

        missing_keywords = set(jd_clean.split()) - set(resume_clean.split())
        st.subheader("🔎 Missing ATS Keywords")
        st.write(list(missing_keywords)[:10])
