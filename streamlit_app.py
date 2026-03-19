from __future__ import annotations

import os

import requests
import streamlit as st


API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")


def api_url(path: str) -> str:
    return f"{API_BASE_URL.rstrip('/')}{path}"


st.set_page_config(
    page_title="Enterprise RAG Pipeline",
    page_icon="RAG",
    layout="wide",
)

st.title("Enterprise RAG Pipeline")
st.caption("Upload a document, index it through the FastAPI backend, and query the knowledge base.")

with st.sidebar:
    st.subheader("Backend")
    st.code(API_BASE_URL)
    if st.button("Check API health", use_container_width=True):
        try:
            response = requests.get(api_url("/health"), timeout=10)
            response.raise_for_status()
            st.success(response.json().get("status", "healthy"))
        except requests.RequestException as exc:
            st.error(f"Health check failed: {exc}")


left, right = st.columns(2)

with left:
    st.subheader("Ingest document")
    uploaded_file = st.file_uploader("Upload a PDF or TXT file", type=["pdf", "txt"])
    if st.button("Ingest", type="primary", use_container_width=True):
        if uploaded_file is None:
            st.warning("Choose a .pdf or .txt file first.")
        else:
            try:
                files = {
                    "file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type or "application/octet-stream")
                }
                response = requests.post(api_url("/ingest"), files=files, timeout=120)
                response.raise_for_status()
                payload = response.json()
                st.success(f"Indexed {payload['chunks_indexed']} chunks from {payload['filename']}.")
            except requests.RequestException as exc:
                st.error(f"Ingest failed: {exc}")

with right:
    st.subheader("Ask a question")
    question = st.text_area(
        "Question",
        placeholder="What are the main findings in the uploaded document?",
        height=140,
    )
    if st.button("Query", use_container_width=True):
        if len(question.strip()) < 5:
            st.warning("Enter a question with at least 5 characters.")
        else:
            try:
                response = requests.post(
                    api_url("/query"),
                    json={"question": question.strip()},
                    timeout=120,
                )
                response.raise_for_status()
                payload = response.json()
                st.markdown("### Answer")
                st.write(payload["answer"])
                st.markdown("### Sources")
                if payload["sources"]:
                    for source in payload["sources"]:
                        st.write(f"- {source}")
                else:
                    st.write("No sources returned.")
            except requests.RequestException as exc:
                st.error(f"Query failed: {exc}")
