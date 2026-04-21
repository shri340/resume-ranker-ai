import streamlit as st
import sqlite3
import hashlib
import PyPDF2
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------- CONFIG ----------------
st.set_page_config(page_title="Resume Ranker AI", layout="wide")

# ---------------- GLASS UI ----------------
st.markdown("""
<style>
body {
    background: linear-gradient(135deg, #0f2027, #203a43, #2c5364);
}
.glass {
    background: rgba(255,255,255,0.08);
    padding: 20px;
    border-radius: 15px;
    backdrop-filter: blur(10px);
}
h1,h2,h3 { color:#00ffe0; }
.stButton>button {
    background: linear-gradient(90deg,#00ffe0,#00c6ff);
    color:black;
    border-radius:10px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- DATABASE ----------------
conn = sqlite3.connect("users.db", check_same_thread=False)
c = conn.cursor()
c.execute("""CREATE TABLE IF NOT EXISTS users(
username TEXT PRIMARY KEY,
password TEXT)""")

def hash_pass(p):
    return hashlib.sha256(p.encode()).hexdigest()

def add_user(u,p):
    c.execute("INSERT INTO users VALUES(?,?)",(u,hash_pass(p)))
    conn.commit()

def login_user(u,p):
    c.execute("SELECT * FROM users WHERE username=? AND password=?",(u,hash_pass(p)))
    return c.fetchone()

# ---------------- SESSION ----------------
if "user" not in st.session_state:
    st.session_state.user=None

# ---------------- AUTH ----------------
def auth():
    st.title("🔐 Resume Ranker AI")

    tab1,tab2=st.tabs(["Login","Signup"])

    with tab1:
        u=st.text_input("Username")
        p=st.text_input("Password",type="password")

        if st.button("Login"):
            if login_user(u,p):
                st.session_state.user=u
                st.success("Logged in!")
                st.rerun()
            else:
                st.error("Invalid credentials")

    with tab2:
        u=st.text_input("New Username")
        p=st.text_input("New Password",type="password")

        if st.button("Signup"):
            try:
                add_user(u,p)
                st.success("Account created!")
            except:
                st.warning("User exists")

# ---------------- MODEL ----------------
@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

model=load_model()

# ---------------- PDF ----------------
def extract_text(file):
    text=""
    pdf=PyPDF2.PdfReader(file)
    for page in pdf.pages:
        text+=page.extract_text() or ""
    return text.lower()

# ---------------- SKILLS ----------------
SKILLS=["python","java","c++","machine learning","deep learning",
"nlp","sql","react","node","aws","docker","tensorflow"]

def get_skills(text):
    return [s for s in SKILLS if s in text]

# ---------------- ATS ----------------
def ats_score(resume,job):
    score=0
    fb=[]

    r=set(get_skills(resume))
    j=set(get_skills(job))

    match=len(r & j)
    score+=match*10

    if match<3: fb.append("Add more relevant skills")
    if len(resume.split())<300: fb.append("Resume too short")
    if "experience" not in resume: fb.append("Add experience section")

    return min(score,100),fb

# ---------------- RANK ----------------
def rank(job,resumes):
    docs=[job]+resumes
    emb=model.encode(docs)

    sim=cosine_similarity([emb[0]],emb[1:])[0]

    results=[]
    for i,r in enumerate(resumes):
        ats,fb=ats_score(r,job)
        final=0.6*sim[i]+0.4*(ats/100)

        results.append({
            "i":i,"sim":sim[i],"ats":ats,
            "final":final,"fb":fb,
            "skills":get_skills(r)
        })

    return sorted(results,key=lambda x:x["final"],reverse=True)

# ---------------- MAIN ----------------
def app():
    st.sidebar.markdown(f"👤 {st.session_state.user}")

    if st.sidebar.button("Logout"):
        st.session_state.user=None
        st.rerun()

    st.title("💎 Resume Ranker AI")

    job=st.text_area("📄 Job Description",height=200)
    files=st.file_uploader("📂 Upload Resumes",type=["pdf"],accept_multiple_files=True)

    if st.button("🚀 Analyze"):
        if not job or not files:
            st.warning("Provide inputs")
            return

        resumes=[]
        names=[]

        with st.spinner("AI analyzing..."):
            for f in files:
                resumes.append(extract_text(f))
                names.append(f.name)

            ranked=rank(job.lower(),resumes)

        st.success("Done!")

        top=ranked[0]
        st.markdown(f"## 🏆 Best: {names[top['i']]} | Score: {top['final']:.3f}")

        chart=[]
        for idx,r in enumerate(ranked):
            i=r["i"]

            st.markdown(f"### #{idx+1} - {names[i]}")
            c1,c2,c3=st.columns(3)

            c1.metric("Final",f"{r['final']:.3f}")
            c2.metric("Similarity",f"{r['sim']:.3f}")
            c3.metric("ATS",r["ats"])

            st.progress(float(r["final"]))
            st.write("Skills:",", ".join(r["skills"]))
            st.write("Feedback:",", ".join(r["fb"]) if r["fb"] else "Strong Resume")

            chart.append({"Candidate":names[i],"Score":r["final"]})

        df=pd.DataFrame(chart)
        st.bar_chart(df.set_index("Candidate"))

# ---------------- ROUTER ----------------
if not st.session_state.user:
    auth()
else:
    app()