from pathlib import Path
from typing import List
from loguru import logger
from tqdm import tqdm

from langchain.schema import Document as LangChainDocument
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader,
)
from llama_index.core import Document as LlamaDocument
from llama_index.core import SimpleDirectoryReader

from configs.settings import get_settings

settings = get_settings()

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".docx", ".md"}

def load_single_file_langchain(file_path: str | Path) -> List[LangChainDocument]:
    """
    Load a single file into LangChain Documents, dispatching on extension.
    Enriches metadata so downstream components don't have to re-derive source info.
    """
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    ext = file_path.suffix.lower()

    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type: {ext}. Supported: {SUPPORTED_EXTENSIONS}"
        )

    logger.info(f"Loading file: {file_path.name} ({ext})")

    try:
        if ext == ".pdf":
            loader = PyPDFLoader(str(file_path))
        elif ext in {".txt", ".md"}:
            loader = TextLoader(str(file_path), encoding="utf-8")
        elif ext == ".docx":
            loader = Docx2txtLoader(str(file_path))
        else:
            raise ValueError(f"No loader mapped for extension: {ext}")

        docs = loader.load()

        for doc in docs:
            doc.metadata.update({
                "source_file": file_path.name,
                "file_path": str(file_path),
                "file_type": ext.lstrip("."),
            })

        logger.success(f"Loaded {len(docs)} page(s) from {file_path.name}")
        return docs

    except Exception as e:
        logger.error(f"Failed to load {file_path.name}: {e}")
        raise

def load_directory_langchain(
    directory: str | Path,
    glob_pattern: str = "**/*",
    show_progress: bool = True,
) -> List[LangChainDocument]:
    """
    Recursively load all supported files from a directory.

    Files that fail to load are skipped with a warning rather than aborting
    the whole batch — one corrupt PDF shouldn't kill an ingestion run.
    """
    directory = Path(directory)

    if not directory.exists():
        raise FileNotFoundError(f"Directory not found: {directory}")

    all_files = []
    for ext in SUPPORTED_EXTENSIONS:
        all_files.extend(directory.rglob(f"*{ext}"))

    if not all_files:
        logger.warning(f"No supported files found in {directory}")
        return []

    logger.info(f"Found {len(all_files)} file(s) in {directory}")

    all_docs = []
    files_iter = tqdm(all_files, desc="Loading files") if show_progress else all_files

    for file_path in files_iter:
        try:
            docs = load_single_file_langchain(file_path)
            all_docs.extend(docs)
        except Exception as e:
            logger.warning(f"Skipping {file_path.name}: {e}")
            continue

    logger.success(f"Total documents loaded: {len(all_docs)}")
    return all_docs

def load_directory_llama(
    directory: str | Path,
    show_progress: bool = True,
) -> List[LlamaDocument]:
    """
    Load a directory via LlamaIndex SimpleDirectoryReader.
    Used by LlamaIndex-native pipelines where LangChain docs aren't the right type.
    """
    directory = Path(directory)

    if not directory.exists():
        raise FileNotFoundError(f"Directory not found: {directory}")

    logger.info(f"Loading directory with LlamaIndex: {directory}")

    try:
        reader = SimpleDirectoryReader(
            input_dir=str(directory),
            recursive=True,
            required_exts=list(SUPPORTED_EXTENSIONS),
        )
        docs = reader.load_data(show_progress=show_progress)
        logger.success(f"LlamaIndex loaded {len(docs)} document(s)")
        return docs

    except Exception as e:
        logger.error(f"LlamaIndex directory load failed: {e}")
        raise

def load_single_file_llama(file_path: str | Path) -> List[LlamaDocument]:
    """Load a single file via LlamaIndex."""
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    logger.info(f"Loading with LlamaIndex: {file_path.name}")

    try:
        reader = SimpleDirectoryReader(input_files=[str(file_path)])
        docs = reader.load_data()
        logger.success(f"LlamaIndex loaded {len(docs)} page(s) from {file_path.name}")
        return docs

    except Exception as e:
        logger.error(f"LlamaIndex file load failed: {e}")
        raise

def langchain_to_llama(docs: List[LangChainDocument]) -> List[LlamaDocument]:
    """
    Convert LangChain Documents to LlamaIndex format.
    Needed when ingestion uses LangChain loaders but retrieval uses a LlamaIndex index.
    """
    return [
        LlamaDocument(text=doc.page_content, metadata=doc.metadata)
        for doc in docs
    ]

def llama_to_langchain(docs: List[LlamaDocument]) -> List[LangChainDocument]:
    """Convert LlamaIndex Documents to LangChain format."""
    return [
        LangChainDocument(page_content=doc.text, metadata=doc.metadata or {})
        for doc in docs
    ]

def get_document_stats(docs: List[LangChainDocument]) -> dict:
    """
    Summarise a document batch for logging and dashboard display.
    Called after ingestion to give the user a sanity-check before chunking.
    """
    if not docs:
        return {
            "total_docs": 0,
            "total_chars": 0,
            "avg_chars_per_doc": 0,
            "unique_sources": [],
        }

    total_chars = sum(len(doc.page_content) for doc in docs)
    unique_sources = list({
        doc.metadata.get("source_file", "unknown") for doc in docs
    })

    return {
        "total_docs": len(docs),
        "total_chars": total_chars,
        "avg_chars_per_doc": round(total_chars / len(docs), 2),
        "unique_sources": unique_sources,
        "num_unique_sources": len(unique_sources),
    }

def load_from_raw_dir(show_progress: bool = True) -> List[LangChainDocument]:
    """Entry point for the API and benchmarker — loads from the configured raw data dir."""
    return load_directory_langchain(
        directory=settings.raw_data_dir,
        show_progress=show_progress,
    )
