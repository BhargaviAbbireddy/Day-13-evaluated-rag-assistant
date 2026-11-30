
import streamlit as st
import sys
from pathlib import Path

# Add src folder to Python path
BASE_DIR = Path(__file__).resolve().parent
sys.path.append(str(BASE_DIR / "src"))

import rag

st.set_page_config(
    page_title="Evaluated RAG Assistant",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 Evaluated RAG Assistant")
st.write(
    "Ask questions about company leave policies, "
    "work-from-home policies, and IT support."
)

@st.cache_resource
def load_rag():
    rag.ingest()
    return True

try:
    load_rag()
    st.success("Knowledge base loaded successfully!")

    query = st.text_input(
        "Enter your question:",
        placeholder="How many casual leaves are employees eligible for?"
    )

    if st.button("Get Answer"):
        if query.strip():
            results = rag.retrieve(query, k=3)

            if results:
                st.subheader("Retrieved Information")

                for item in results:
                    st.write(item["text"])
                    st.caption(f"Source: {item['source']} | Chunk: {item['id']}")
                    st.divider()
            else:
                st.warning("No relevant information found.")
        else:
            st.warning("Please enter a question.")

except Exception as error:
    st.error(f"An error occurred: {error}")

