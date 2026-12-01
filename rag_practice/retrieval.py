from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import InMemoryVectorStore

EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
EMBEDDING_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"


class E5Embeddings(Embeddings):
    def __init__(self) -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(
            EMBEDDING_MODEL, revision=EMBEDDING_REVISION, device="cpu"
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(
            [f"passage: {text}" for text in texts], normalize_embeddings=True
        ).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.model.encode(f"query: {text}", normalize_embeddings=True).tolist()


def build_retriever(articles: dict[str, dict], top_k: int):
    documents = [
        Document(
            id=article_id,
            page_content=f"{article['title']}\n{article['text']}",
            metadata={"article_id": article_id},
        )
        for article_id, article in articles.items()
    ]
    store = InMemoryVectorStore(E5Embeddings())
    store.add_documents(documents)
    return store.as_retriever(search_kwargs={"k": top_k})
