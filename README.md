# vector-indexing-pipeline
Vector index ingestion pipeline for RAG. Originally built on Azure AI Search and Blob Stroage; adapted to run locally on ChromaDB.

## Indexer
The indexer processes .pdf, .docx, .csv and .xlsx files. It does not process images or text inside images.

### Features
- There is no size limit for files to be ingested
- At the end of the indexing process, feedback is provided to tell you what files were successfully ingested and what weren't
- Pulls files from file storage to ingest. Will check to make sure not to reindex files that have already been indexed unless they have been modified after being indexed
- Keeps track of file indexing date, file type, and file name to be added as metadata when embedding a file into the vector index
- Each row in a csv file is treated as its own document inside the index
- You can adjust several parameters of the Indexer
  - `chunk_size` (default: 500) – refers to the token size of the context that will be inserted into the index
  - `pages_per_batch` (default: 500) - number of pages in a pdf/word document will be loaded at a time for processing
  - `rows_per_batch` (default: 1000) - number of rows in a csv file that will be loaded at a time for processing
- Uses efficient processing techniques
  - Loads files in batches to conserve memory
  - Uses batching when uploading to index for faster upload speeds
  - Uses chunking to make embedding model calls faster
  - Has retry behavior implemented for embedding model calls

### Caveats
- For .docx, you need to convert all equations in the file to LaTeX linear
- We ignore anything that is not text (e.g. images)
- Cannot do data analysis on csv files, only text retrieval
- Equations are finnicky in pdfs
