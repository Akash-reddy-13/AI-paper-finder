import streamlit as st
import requests
import xml.etree.ElementTree as ET
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

@st.cache_resource
def load_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

model = load_model()

def fetch_papers(query, max_results=20):
    url = "http://export.arxiv.org/api/query"
    params = {
        "search_query": f"all:{query}",
        "start": 0,
        "max_results": max_results,
        "sortBy": "relevance"
    }
    response = requests.get(url, params=params)
    root = ET.fromstring(response.content)
    ns = {"atom": "http://www.w3.org/2005/Atom"}

    papers = []
    for entry in root.findall("atom:entry", ns):
        title = entry.find("atom:title", ns).text.strip()
        abstract = entry.find("atom:summary", ns).text.strip()
        link = entry.find("atom:id", ns).text.strip()
        authors = [a.find("atom:name", ns).text for a in entry.findall("atom:author", ns)]
        published = entry.find("atom:published", ns).text[:4]
        papers.append({
            "title": title,
            "abstract": abstract,
            "link": link,
            "authors": ", ".join(authors[:3]),
            "year": int(published)
        })
    return papers

def rank_papers(query, papers):
    query_embedding = model.encode([query])
    paper_embeddings = model.encode([p["abstract"] for p in papers])

    index = faiss.IndexFlatL2(paper_embeddings.shape[1])
    index.add(np.array(paper_embeddings))

    _, indices = index.search(np.array(query_embedding), len(papers))
    return [papers[i] for i in indices[0]]

# ---- Streamlit UI ----
st.set_page_config(page_title="Research Paper Finder", page_icon="📄", layout="wide")
st.title("Research Paper Finder")
st.markdown("Search millions of research papers and get AI-ranked results based on your topic.")

query = st.text_input("Enter a topic", placeholder="e.g. machine learning in healthcare")

col1, col2, col3 = st.columns(3)
with col1:
    num_results = st.slider("Number of results", min_value=5, max_value=30, value=10)
with col2:
    start_year = st.number_input("From year", min_value=2000, max_value=2026, value=2020)
with col3:
    end_year = st.number_input("To year", min_value=2000, max_value=2026, value=2026)

if st.button("Search") and query:
    with st.spinner("Fetching and ranking papers..."):
        papers = fetch_papers(query, max_results=50)

        # Apply year filter
        filtered = [p for p in papers if start_year <= p["year"] <= end_year]

        if not filtered:
            st.warning(f"No papers found between {start_year} and {end_year}. Try a wider year range.")
        else:
            ranked = rank_papers(query, filtered)
            ranked = ranked[:num_results]

            st.success(f"Found {len(ranked)} papers for: **{query}** ({start_year}–{end_year})")
            st.divider()

            for i, paper in enumerate(ranked):
                with st.expander(f"{i+1}. {paper['title']} ({paper['year']})"):
                    st.markdown(f"**Authors:** {paper['authors']}")
                    st.markdown(f"**Year:** {paper['year']}")
                    st.markdown(f"**Abstract:** {paper['abstract']}")
                    st.markdown(f"[Read Full Paper]({paper['link']})")