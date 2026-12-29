import json, os, time, uuid
from pathlib import Path
import pandas as pd
import streamlit as st

st.set_page_config(page_title="AdaptiveRAG", page_icon="🔎", layout="wide")

# Streamlit secrets -> environment variables (locally, existing env vars also work)
try:
    for k, v in st.secrets.items():
        if isinstance(v, str):
            os.environ[k] = v
except FileNotFoundError:
    pass

import rag   # after secrets, so CORPUS / DOMAIN / SITES apply

LOG = Path(__file__).parent / "feedback.jsonl"

def log(row):
    with LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")

@st.cache_resource(show_spinner="Loading models and building the index...")
def warm_up():
    return rag.state()

warm_up()
st.title("AdaptiveRAG")
st.caption("Routes each question to a retriever, judges the evidence and answers with citations.")
ask_tab, compare_tab = st.tabs(["Ask", "Compare retrievers"])

with ask_tab:
    with st.form("ask"):
        q = st.text_input("Question", "How do I run tasks after returning a response?",
                          max_chars=500)
        go = st.form_submit_button("Ask", type="primary")
    if go and q.strip():
        if not os.getenv("GROQ_API_KEY"):
            st.error("GROQ_API_KEY is not set.")
        else:
            try:
                with st.spinner("Working..."):
                    start = time.perf_counter()
                    r = rag.ask(q.strip())
                    r.update(seconds=round(time.perf_counter() - start, 2),
                             answer_id=uuid.uuid4().hex[:8], question=q.strip())
                st.session_state.result = r
                log({"type": "answer", **r})
            except Exception as e:
                st.session_state.pop("result", None)
                st.error("Rate limit reached. Wait a minute and retry." if "429" in str(e)
                         else f"Request failed ({type(e).__name__}).")
                print(e)
    r = st.session_state.get("result")
    if r:
        a, b, c, d = st.columns(4)
        a.metric("Route", r["route"])
        b.metric("Evidence", r["evidence"])
        c.metric("Web search", "yes" if r["used_web"] else "no")
        d.metric("Seconds", r["seconds"])
        st.subheader(r["question"])
        st.markdown(r["answer"])
        if r["sources"]:
            st.markdown("**Sources**")
            for s in r["sources"]:
                st.text(s)
        vote = st.feedback("thumbs", key=f"vote_{r['answer_id']}")
        if vote is not None and st.session_state.get("voted") != (r["answer_id"], vote):
            log({"type": "feedback", "answer_id": r["answer_id"], "score": float(vote)})
            st.session_state.voted = (r["answer_id"], vote)

with compare_tab:
    st.write("Same query, four retrievers. No LLM calls.")
    default_compare_query = st.session_state.get("result", {}).get(
        "question", "What attributes does UploadFile have?"
    )
    with st.form("compare"):
        query = st.text_input("Query", default_compare_query, max_chars=500)
        k = st.slider("Chunks", 1, 10, 3)
        run = st.form_submit_button("Compare")
    if run and query.strip():
        results, timing = {}, {}
        for name, fn in rag.RETRIEVERS.items():
            try:
                start = time.perf_counter()
                results[name] = fn(query.strip(), k=k)
                timing[name] = (time.perf_counter() - start) * 1000
            except Exception as e:
                st.error(f"{name} failed: {type(e).__name__}: {e}")
        if results:
            st.session_state.compare_result = (results, timing)
    if "compare_result" in st.session_state:
        results, timing = st.session_state.compare_result
        rows = max(len(d) for d in results.values())
        st.markdown("**Source file and chunk at each rank**")
        def location(doc):
            source = doc.metadata.get("source", "")
            chunk_id = doc.metadata.get("chunk_id")
            return f"{source} [chunk {chunk_id}]" if chunk_id is not None else source

        st.dataframe(pd.DataFrame(
            {name: [location(docs[i]) if i < len(docs) else "" for i in range(rows)]
             for name, docs in results.items()},
            index=pd.Index(range(1, rows + 1), name="rank")))
        st.caption("Latency: " + " | ".join(f"{n} {t:.0f} ms" for n, t in timing.items()))
        for tab, (name, docs) in zip(st.tabs(list(results)), results.items()):
            with tab:
                for i, doc in enumerate(docs, 1):
                    with st.expander(f"{i}. {location(doc)}", expanded=i == 1):
                        st.code(doc.page_content, language=None, wrap_lines=True)