import chromadb
from chromadb.api.types import Metadata
from pathlib import Path
import uuid
from .FileStore import FileStore
from .Indexer import Indexer
from datetime import datetime, timezone

class VectorStore:
    def __init__(
            self,
            folder_path: str,
            model_name: str = "BAAI/bge-small-en-v1.5",
            tokens_per_chunk: int = 500,
            chunk_overlap_tokens: int = 50,
            rows_per_batch: int = 1000,
            device: str | None = None,
            file_store: FileStore | None = None
        ) -> None:
        # set db space
        source = Path(folder_path)
        source.mkdir(parents=True, exist_ok=True)

        # setup db
        self.db = chromadb.PersistentClient(folder_path)
        self.collection = self.db.get_or_create_collection(source.name, embedding_function=None)

        # setup indexer
        self.indexer = Indexer(model_name, tokens_per_chunk, chunk_overlap_tokens, rows_per_batch, device)

        # connect file store
        self.file_store = file_store

    def sync(self) -> None:
        if self.file_store is None:
            raise RuntimeError("Call connect() with a FileStore before syncing.")

        # delete files that are missing
        storage_files = self.file_store.list_files()
        self._remove_missing_files(storage_files)
        
        # iterate through each file, embed, and add to db
        for file_name in storage_files:
            try:
                self._index_file(file_name, self.file_store)
            except Exception as e:
                print(f"Failed to index {file_name}: {e}")

    def _remove_missing_files(self, storage_files: list[str]) -> None:
        metadatas = self.collection.get(include=["metadatas"])["metadatas"] or []
        indexed_files = set(str(metadata["filename"]) for metadata in metadatas)

        removed_files = indexed_files - set(storage_files)
        for file in removed_files:
            self.delete_file(file)

    def _index_file(self, file_name: str, file_store: FileStore) -> None:
        file_info = file_store.get_info(file_name)
        modified = file_info.modified.timestamp()
        existing = self.collection.get(where={"filename": file_name}, include=["metadatas"], limit=1)["metadatas"]

        # skip if file exists and is unchanged
        if existing and existing[0].get("last_modified") == modified:
            return

        # download file and embed
        data = file_store.download(file_name)
        embeddings, documents = self.indexer.embed_file(data, file_info.extension)
        metadata: Metadata = {
            "filename": file_name,
            "date_indexed": datetime.now(tz=timezone.utc).isoformat(),
            "type": file_info.extension,
            "last_modified": modified
        }

        # delete file if it exists
        self.delete_file(file_name)

        # upload in batches
        batch_size = self.db.get_max_batch_size()
        try:
            for i in range(0, len(embeddings), batch_size):
                batch = documents[i:i+batch_size]
                metadatas: list[Metadata] = [metadata for _ in batch]

                self.collection.add(
                    ids=[str(uuid.uuid4()) for _ in batch],
                    embeddings=embeddings[i:i+batch_size],
                    documents=batch,
                    metadatas=metadatas,
                )    
        except Exception as e:
            self.delete_file(file_name) # remove partial chunks
            raise Exception(f"Failed to add {file_name}: {e}")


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
        embedded_query = self.indexer.embed_query(text)
        return self.collection.query(
            query_embeddings=embedded_query,
            n_results=top_n
        )

    def connect(self, file_store: FileStore) -> None:
        self.file_store = file_store

    def empty(self) -> None:
        collection_name = self.collection.name
        self.db.delete_collection(collection_name)
        self.collection = self.db.create_collection(collection_name, embedding_function=None)