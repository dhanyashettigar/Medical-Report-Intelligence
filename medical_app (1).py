import streamlit as st
import os
import tempfile

st.set_page_config(page_title="MedReport AI", page_icon="🩺", layout="wide")
st.title("🩺 Medical Report Intelligence Assistant")
st.divider()


def get_groq_key():
    """Look for the key in Streamlit secrets, then env vars. Return None if not found."""
    try:
        if "GROQ_API_KEY" in st.secrets:
            return st.secrets["GROQ_API_KEY"]
    except Exception:
        pass  # no secrets.toml present
    return os.getenv("GROQ_API_KEY")


def get_model_name():
    """Model ID is configurable so future Groq deprecations don't need a code change."""
    default = "openai/gpt-oss-120b"
    try:
        if "GROQ_MODEL" in st.secrets:
            return st.secrets["GROQ_MODEL"]
    except Exception:
        pass
    return os.getenv("GROQ_MODEL", default)


@st.cache_resource(show_spinner=False)
def load_embeddings():
    from langchain_community.embeddings import HuggingFaceEmbeddings
    return HuggingFaceEmbeddings(model_name="BAAI/bge-large-en-v1.5")


groq_key = get_groq_key()

with st.sidebar:
    st.header("⚙️ Setup")
    if not groq_key:
        st.error("GROQ_API_KEY is not configured. Add it in Streamlit secrets and reboot the app.")
    uploaded_file = st.file_uploader("Upload Medical Report (PDF)", type=["pdf"])
    process_btn = st.button("🔍 Analyse Report", use_container_width=True)
    st.warning("⚠️ For informational purposes only. Always consult a doctor.")

if "messages" not in st.session_state:
    st.session_state.messages = []
if "qa_chain" not in st.session_state:
    st.session_state.qa_chain = None

if process_btn:
    if not groq_key or not uploaded_file:
        st.sidebar.error("Please upload a PDF and make sure GROQ_API_KEY is configured.")
    else:
        with st.spinner("Reading report..."):
            from langchain_community.document_loaders import PyPDFLoader
            from langchain_text_splitters import RecursiveCharacterTextSplitter
            from langchain_community.vectorstores import FAISS
            from langchain_openai import ChatOpenAI
            from langchain_core.prompts import PromptTemplate
            from langchain_core.runnables import RunnablePassthrough
            from langchain_core.output_parsers import StrOutputParser

            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.read())
                tmp_path = tmp.name

            documents = PyPDFLoader(tmp_path).load()
            docs = RecursiveCharacterTextSplitter(
                chunk_size=500, chunk_overlap=50
            ).split_documents(documents)

            vectorstore = FAISS.from_documents(docs, load_embeddings())
            retriever = vectorstore.as_retriever(search_kwargs={"k": 6})

            llm = ChatOpenAI(
                model=get_model_name(),
                api_key=groq_key,
                base_url="https://api.groq.com/openai/v1",
            )

            prompt = PromptTemplate(
                template="""You are a medical report assistant. Explain in simple language. Flag abnormal values with ⚠️.
Context: {context}
Question: {question}
Answer:""",
                input_variables=["context", "question"],
            )

            def fmt(docs):
                return "\n\n".join(d.page_content for d in docs)

            st.session_state.qa_chain = (
                {"context": retriever | fmt, "question": RunnablePassthrough()}
                | prompt | llm | StrOutputParser()
            )
            st.session_state.messages = []
            os.unlink(tmp_path)
        st.sidebar.success(f"✅ Done! {len(documents)} pages loaded.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

ready = st.session_state.qa_chain is not None

if not ready:
    st.info("📄 Step 1: upload your PDF in the sidebar. Step 2: click **Analyse Report**. "
            "The chat box unlocks once the report is processed.")

user_input = st.chat_input(
    "Ask about your report..." if ready else "Analyse a report first to enable chat",
    disabled=not ready,
)

if ready and user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.write(user_input)
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                answer = st.session_state.qa_chain.invoke(user_input)
            except Exception as e:
                answer = f"⚠️ Something went wrong while contacting the model: {type(e).__name__}"
        st.write(answer)
    st.session_state.messages.append({"role": "assistant", "content": answer})
