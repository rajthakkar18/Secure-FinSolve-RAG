import streamlit as st
import os
import torch

# --- 1. CRITICAL PATCH FOR WINDOWS/STREAMLIT ---
if not hasattr(torch.classes, "__path__"):
    torch.classes.__path__ = []

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_groq import ChatGroq

# --- 2. PAGE CONFIGURATION ---
st.set_page_config(
    page_title="FinSolve Intelligence", 
    page_icon="🤖", 
    layout="centered"
)

# --- 3. CUSTOM CSS STYLING ---
st.markdown("""
    <style>
    /* Styling chat bubbles */
    .stChatMessage { border-radius: 15px; padding: 10px; margin-bottom: 12px; }
    /* Footer and Header adjustments */
    header {visibility: hidden;}
    .main { background-color: #f8f9fa; }
    </style>
    """, unsafe_allow_html=True)

# --- 4. SECRETS LOADING ---
try:
    groq_api_key = st.secrets["GROQ_API_KEY"]
except Exception:
    st.error("Error: GROQ_API_KEY not found in secrets.toml.")
    st.stop()

# --- 5. RESOURCE CACHING ---
@st.cache_resource
def load_resources():
    # Use CPU for local embeddings to avoid Windows meta-tensor errors
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'}
    )
    
    current_dir = os.path.dirname(os.path.abspath(__file__))
    persist_directory = os.path.join(current_dir, "chroma_db")
    
    vector_db = Chroma(
        persist_directory=persist_directory, 
        embedding_function=embeddings
    )
    
    # Using Llama 3.1 8B Instant (Current standard for 2026)
    llm_engine = ChatGroq(
        groq_api_key=groq_api_key, 
        model_name="llama-3.1-8b-instant"
    )
    
    return vector_db, llm_engine

db, llm = load_resources()

# --- 6. CONVERSATION MEMORY SETUP ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- 7. SIDEBAR & ACCESS CONTROL ---
with st.sidebar:
    st.title("🛡️ Access Panel")
    user_role = st.selectbox(
        "Current Identity:", 
        ["Employee", "Finance", "HR", "Marketing", "Engineering", "C-Level"]
    )
    st.info(f"Access Level: **{user_role}**")
    
    if st.button("Clear Conversation"):
        st.session_state.messages = []
        st.rerun()
    
    st.markdown("---")
    st.caption("FinSolve Digital Transformation v2.0")

# --- 8. UI HEADER ---
st.title("🤖 FinSolve Intelligence")
st.markdown("How can I assist you with company data today?")

# --- 9. DISPLAY CHAT HISTORY ---
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- 10. CHAT INPUT & RAG LOGIC ---
if prompt := st.chat_input("Ask about policies, reports, or campaigns..."):
    # Add user message to history
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # RBAC FILTER: Only see role-specific or general data
    role_tag = user_role.lower()
    search_filter = None if role_tag == "c-level" else {"role": {"$in": [role_tag, "general"]}}

    # Retrieval Stage
    with st.spinner("Searching records..."):
        docs = db.similarity_search(prompt, k=3, filter=search_filter)
        context_text = "\n\n".join([d.page_content for d in docs])
        
        # History Context (Last 2 exchanges for continuity)
        history = "\n".join([f"{m['role']}: {m['content']}" for m in st.session_state.messages[-3:-1]])

        full_prompt = f"""
        System: You are a professional FinSolve AI assistant. 
        Context: {context_text}
        History: {history}
        User Question: {prompt}
        Answer only using the context provided. If unsure, say you lack permissions or information.
        """
        
        # Generation Stage
        if docs:
            response_content = llm.invoke(full_prompt).content
        else:
            response_content = "I do not have access to that information or no matching records were found."

    # Display assistant response
    with st.chat_message("assistant"):
        st.markdown(response_content)
        if docs:
            st.caption(f"📍 Data sourced from: {user_role if user_role != 'C-Level' else 'Master'} Archives")

    st.session_state.messages.append({"role": "assistant", "content": response_content})