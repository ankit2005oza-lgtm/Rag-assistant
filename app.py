import streamlit as st
from pypdf import PdfReader
import rag
import ui

st.set_page_config(page_title="Agentic RAG Assistant", page_icon="📚")
ui.header("📚 Agentic RAG Knowledge Assistant", "Chat with your documents and see where every answer comes from.",
          [("Your documents", "Upload PDF or TXT files and ask anything."),
           ("Agentic search", "Searches again when the first results are not enough."),
           ("Shows sources", "Open any answer to check the passages used.")])

with st.sidebar:
    files = st.file_uploader("PDF or TXT", type=["pdf", "txt"], accept_multiple_files=True)
    if st.button("Clear chat"):
        st.session_state.chat = []

if files:
    st.session_state.demo = False
elif st.button("Try with a sample document", type="primary"):
    st.session_state.demo = True

if not files and not st.session_state.get("demo"):
    st.info("Upload a document from the sidebar, or try the sample.")
    ui.footer("Python · Streamlit · pypdf · Gemini API")
    st.stop()

def read(f):
    f.seek(0)
    if f.name.lower().endswith(".pdf"):
        return "\n".join(page.extract_text() or "" for page in PdfReader(f).pages)
    return f.read().decode("utf-8", "ignore")

try:
    signature = [(f.name, f.size) for f in files] or "sample"
    if st.session_state.get("signature") != signature:
        store = rag.VectorStore()
        with st.spinner("Indexing documents..."):
            for f in files:
                store.add(f.name, read(f))
            if not files:
                with open("sample.txt", encoding="utf-8") as sample:
                    store.add("sample.txt", sample.read())
        st.session_state.update(signature=signature, store=store, chat=[])
except Exception as e:
    st.error(f"Indexing failed: {e}")
    st.stop()

if not st.session_state.store.items:
    st.warning("No text found. Scanned PDFs are not supported.")
    st.stop()
st.sidebar.success(f"{len(st.session_state.store.items)} chunks indexed")
st.session_state.setdefault("chat", [])

for role, message in st.session_state.chat:
    st.chat_message(role).write(message)

typed = st.chat_input("Ask about your documents")
if not files and not st.session_state.chat:
    for col, text in zip(st.columns(3), ["How many paid leaves?", "What are office hours?", "How long is probation?"]):
        if col.button(text):
            typed = text

if question := typed:
    st.chat_message("user").write(question)
    try:
        with st.spinner("Searching..."):
            reply, sources, queries = rag.answer(st.session_state.store, question, st.session_state.chat)
        with st.chat_message("assistant"):
            st.write(reply)
            with st.expander("Sources and search steps"):
                st.write("Searched: " + " → ".join(queries))
                for name, text, score in sources:
                    st.caption(f"**{name}** (match {score}): {text[:250]}...")
        st.session_state.chat += [("user", question), ("assistant", reply)]
    except Exception as e:
        st.error(str(e))
