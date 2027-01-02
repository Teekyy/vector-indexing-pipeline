from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders.blob_loaders import Blob
from langchain_community.document_loaders.parsers import PyMuPDFParser
from chromadb.api.types import PyEmbeddings
import pandas as pd
import io
import docx
from docx.table import Table

class Indexer:
    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        tokens_per_chunk: int = 500,
        chunk_overlap_tokens: int = 50,
        rows_per_batch: int = 1000,
        device: str | None = None
    ):
        self.model = SentenceTransformer(model_name, device=device)
        self._tokenizer = self.model.tokenizer
        
        # the model's special tokens count toward its limit
        limit = (self.model.max_seq_length or 512) - self._tokenizer.num_special_tokens_to_add()
        if not 0 < tokens_per_chunk <= limit:
            raise ValueError(f"tokens_per_chunk must be between 1 and {limit} for {model_name}")

        self.rows_per_batch = rows_per_batch
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=tokens_per_chunk,
            chunk_overlap=chunk_overlap_tokens,
            length_function=lambda text: len(self._tokenizer.encode(text, add_special_tokens=False)),
        )

    def embed_file(self, data: bytes, file_type: str) -> tuple[PyEmbeddings, list[str]]:
        # Index the file depending on its format
        if file_type == '.pdf':
            return self._embed_pdf(data)
        elif file_type == '.docx':
            return self._embed_docx(data)
        elif file_type == '.csv':
            return self._embed_csv(data)
        elif file_type == '.xlsx':
            return self._embed_excel(data)
        else:
            raise Exception("This file type is not supported.")

    def _embed_pdf(self, data: bytes) -> tuple[PyEmbeddings, list[str]]:
        # Load the PDF
        pdf = PyMuPDFParser().parse(Blob.from_data(data))

        # chunk documents
        documents = self._splitter.split_documents(pdf)
        chunks = [document.page_content for document in documents]

        # embed documents
        embeddings = self.model.encode(chunks, normalize_embeddings=True)
        return embeddings.tolist(), chunks

    def _embed_docx(self, data: bytes) -> tuple[PyEmbeddings, list[str]]:
        # Load the file
        blocks = []
        for block in docx.Document(io.BytesIO(data)).iter_inner_content():
            if isinstance(block, Table):
                blocks += [
                    " | ".join(cell.text for cell in row.cells)
                    for row in block.rows
                ]
            else:
                blocks.append(block.text)

        # chunk documents
        chunks = self._splitter.split_text("\n".join(blocks))

        # embed documents
        embeddings = self.model.encode(chunks, normalize_embeddings=True)
        return embeddings.tolist(), chunks

    def _embed_csv(self, data: bytes) -> tuple[PyEmbeddings, list[str]]:
        embeddings, documents = [], []
        for batch in pd.read_csv(io.BytesIO(data), dtype=str, chunksize=self.rows_per_batch):
            batch_embeddings, batch_documents = self._embed_df(batch)
            embeddings += batch_embeddings
            documents += batch_documents

        return embeddings, documents

    def _embed_excel(self, data: bytes) -> tuple[PyEmbeddings, list[str]]:
        embeddings, documents = [], []
        
        skip_rows = 0
        while True:
            batch = pd.read_excel(io.BytesIO(data), dtype=str, skiprows=range(1, skip_rows + 1), nrows=self.rows_per_batch)
            if batch.empty:
                break

            batch_embeddings, batch_documents = self._embed_df(batch)
            embeddings += batch_embeddings
            documents += batch_documents

            # Jump rows to the next batch
            skip_rows += self.rows_per_batch

        return embeddings, documents
    
    
    def _embed_df(self, df) -> tuple[PyEmbeddings, list[str]]:
        # Load the df
        df.dropna(inplace=True, how='all')
        column_names = list(df.columns)
        rows = [
            ', '.join([f'{key}: {value}' for key, value in zip(column_names, row)])
            for _, row in df.iterrows()
        ]

        # chunk data
        chunks = []
        for row in rows:
            chunks += self._splitter.split_text(row)

        # embed documents
        embeddings = self.model.encode(chunks, normalize_embeddings=True)
        return embeddings.tolist(), chunks

    def embed_query(self, text: str) -> PyEmbeddings:
        return self.model.encode([text], normalize_embeddings=True).tolist()