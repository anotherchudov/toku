from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient, models
from tqdm import tqdm
from type_definitions.kb import KbItem
from utils import load_kb

QDRANT_TIMEOUT_SECONDS = 5


class VectorSearchRetriever:
    def __init__(self, data_path: str):

        self.client = QdrantClient(":memory:")

        self.client.create_collection(
            collection_name="documents",
            vectors_config=models.VectorParams(
                size=768, distance=models.Distance.COSINE
            ),
        )

        self.embeddings_model = SentenceTransformer(
            "jinaai/jina-embeddings-v5-text-nano-retrieval",
            trust_remote_code=True,
        )

        kb_items = load_kb(data_path)
        for ix, kb_item in tqdm(
            enumerate(kb_items), desc="Populating vector DB", total=len(kb_items)
        ):
            self.client.upsert(
                collection_name="documents",
                points=[
                    models.PointStruct(
                        id=ix,
                        vector=self.embeddings_model.encode(kb_item.content),
                        payload=kb_item.model_dump(),
                    )
                ],
            )

    def search(self, query: str, top_k: int) -> list[KbItem]:
        query_embedding = self.embeddings_model.encode(query)

        results = self.client.query_points(
            collection_name="documents",
            query=query_embedding,
            limit=top_k,
            timeout=QDRANT_TIMEOUT_SECONDS,
        ).points
        return [KbItem(**x.payload) for x in results]
