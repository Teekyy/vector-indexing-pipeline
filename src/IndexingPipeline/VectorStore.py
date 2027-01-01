import chromadb
from chromadb.api.types import Metadata, PyEmbeddings
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from pathlib import Path
import uuid

class VectorStore:
    def __init__(self, folder_path: str, model_name: str, device: str = "cpu") -> None:
        # set db space
        source = Path(folder_path)
        source.mkdir(parents=True, exist_ok=True)

        # create embedding model
        self.embedder = SentenceTransformerEmbeddingFunction(model_name=model_name, device=device)

        # create db
        self.db = chromadb.PersistentClient(folder_path)
        self.collection = self.db.get_or_create_collection(source.name, embedding_function=self.embedder) # type: ignore

    def upload_docs(
            self,
            embeddings: PyEmbeddings,
            documents: list[str],
            metadatas: list[Metadata]
        ) -> None:
        embeddings_count = len(embeddings)
        documents_count = len(documents)
        metadatas_count = len(metadatas)

        if not embeddings_count == documents_count == metadatas_count:
            raise ValueError(f"Embeddings ({embeddings_count}), documents ({documents_count}), metadatas ({metadatas_count}) must be the same.")

        if not embeddings:
            raise ValueError(f"You must pass non-empty data.")

        ids = [str(uuid.uuid4()) for _ in range(embeddings_count)]

        self.collection.add(
            ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas
        )

    def file_exists(self, file_name: str) -> bool:
        results = self.collection.get(
            where={"filename": file_name},
            include=[],
            limit=1
        )

        return len(results["ids"]) > 0

    def delete_file(self, file_name: str) -> None:
        self.collection.delete(where={"filename": file_name})

    def get_chunks(self, file_name: str, limit: int = 50):
        return self.collection.get(where={"filename": file_name}, limit=limit)

    def query(self, text: str, top_n: int = 10):
        return self.collection.query(
            query_texts=[text],
            n_results=top_n
        )

    def empty(self) -> None:
        collection_name = self.collection.name
        self.db.delete_collection(collection_name)
        self.collection = self.db.create_collection(collection_name, self.embedder) # type: ignore