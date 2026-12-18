"""Streamlit frontend for the Enterprise GenAI Knowledge Assistant."""

import os
import requests
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(
    page_title="Enterprise GenAI Knowledge Assistant",
    page_icon="📚",
    layout="wide",
)

st.title("📚 Enterprise GenAI Knowledge Assistant")
st.caption("Ask grounded questions across your indexed documents with inline citations.")


def fetch_documents() -> dict:
    try:
        res = requests.get(f"{API_BASE_URL}/documents", timeout=10)
        res.raise_for_status()
        return res.json()
    except requests.RequestException as exc:
        st.sidebar.error(f"Backend unreachable: {exc}")
        return {"documents": [], "total_chunks": 0}


with st.sidebar:
    st.header("📄 Document Manager")

    uploaded_file = st.file_uploader(
        "Upload a document",
        type=["pdf", "docx", "txt", "csv", "xlsx", "json"],
    )
    if uploaded_file is not None and st.button("Upload & Index", use_container_width=True):
        with st.spinner("Chunking, embedding, and indexing..."):
            try:
                files = {"file": (uploaded_file.name, uploaded_file.getvalue())}
                res = requests.post(f"{API_BASE_URL}/documents/upload", files=files, timeout=120)
                if res.status_code == 200:
                    data = res.json()
                    st.success(f"Indexed {data['chunks_indexed']} chunks from {data['filename']}.")
                    st.rerun()
                else:
                    st.error(res.json().get("detail", "Upload failed."))
            except requests.RequestException as exc:
                st.error(f"Upload error: {exc}")

    st.divider()
    st.subheader("Indexed Documents")
    doc_data = fetch_documents()
    docs = doc_data.get("documents", [])
    st.caption(f"Total chunks: **{doc_data.get('total_chunks', 0)}**")

    if not docs:
        st.info("No documents indexed yet. Upload a file above to get started.")
    else:
        for doc in docs:
            col1, col2 = st.columns([3, 1])
            with col1:
                st.markdown(f"**{doc['source']}**\n\n`{doc['file_type']}` · {doc['chunks']} chunks")
            with col2:
                if st.button("🗑️", key=f"del_{doc['source']}", help=f"Delete {doc['source']}"):
                    try:
                        del_res = requests.delete(f"{API_BASE_URL}/documents/{doc['source']}", timeout=15)
                        if del_res.status_code == 200:
                            st.success(f"Deleted {doc['source']}")
                            st.rerun()
                        else:
                            st.error(del_res.json().get("detail", "Delete failed."))
                    except requests.RequestException as exc:
                        st.error(f"Delete error: {exc}")

    st.divider()
    top_k = st.slider("Top-K Chunks to Retrieve", min_value=1, max_value=10, value=4)


if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("citations"):
            with st.expander("View Citations"):
                for cite in msg["citations"]:
                    st.markdown(
                        f"**[{cite['id']}] {cite['source']}** ({cite['location']}) "
                        f"— Score: `{cite['score']}`\n\n> {cite['excerpt']}"
                    )

if question := st.chat_input("Ask a question about your uploaded documents..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents and generating answer..."):
            try:
                res = requests.post(
                    f"{API_BASE_URL}/chat",
                    json={"question": question, "top_k": top_k},
                    timeout=60,
                )
                if res.status_code == 200:
                    payload = res.json()
                    answer = payload.get("answer", "")
                    citations = payload.get("citations", [])
                    st.markdown(answer)
                    if citations:
                        with st.expander("View Citations"):
                            for cite in citations:
                                st.markdown(
                                    f"**[{cite['id']}] {cite['source']}** ({cite['location']}) "
                                    f"— Score: `{cite['score']}`\n\n> {cite['excerpt']}"
                                )
                    st.session_state.messages.append(
                        {"role": "assistant", "content": answer, "citations": citations}
                    )
                else:
                    err_msg = res.json().get("detail", "Failed to get a response from the backend.")
                    st.error(err_msg)
            except requests.RequestException as exc:
                st.error(f"Could not reach backend API: {exc}")
