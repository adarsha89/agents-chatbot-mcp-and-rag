from langchain_core.documents import Document
from langchain_core.tools import tool

from rag.ingest import build_store



if __name__ == "__main__":
    store = build_store()

    for doc, score in store.similarity_search_with_relevance_scores(query="how long for a refund?", k=3):
        print(round(score, 3))

    retriever = store.as_retriever(search_type="similarity_score_threshold",
                                   search_kwargs={"k": 4, "score_threshold": 0.3})
    documents = retriever.invoke("refund window")
    for document in documents:
        print(f"document is: {document.page_content}")




