import io
import pandas as pd
from pathlib import Path
from typing import List, Tuple
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from backend.config import settings


class DocumentProcessor:
    def __init__(self):
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

    def process_file(self, file_bytes: bytes, filename: str) -> Tuple[List[Document], str]:
        ext = Path(filename).suffix.lower()
        if ext == ".csv":
            return self._process_csv(file_bytes, filename)
        elif ext == ".pdf":
            return self._process_pdf(file_bytes, filename)
        elif ext in (".txt", ".md"):
            return self._process_text(file_bytes, filename)
        else:
            raw = file_bytes.decode("utf-8", errors="ignore")
            return self._chunk_text(raw, filename), raw[:2000]

    def _process_csv(self, file_bytes: bytes, filename: str) -> Tuple[List[Document], str]:
        df = pd.read_csv(io.BytesIO(file_bytes))
        summary_lines = [
            f"Dataset: {filename}",
            f"Shape: {df.shape[0]} rows × {df.shape[1]} columns",
            f"Columns: {', '.join(df.columns.tolist())}",
            "",
            "Statistical Summary:",
            df.describe(include="all").to_string(),
            "",
            "Sample Data (first 20 rows):",
            df.head(20).to_string(index=False),
        ]

        if "Review" in df.columns:
            reviews = df["Review"].dropna().unique().tolist()[:50]
            summary_lines += ["", "Customer Reviews:", *[f"- {r}" for r in reviews]]

        full_text = "\n".join(summary_lines)
        return self._chunk_text(full_text, filename), full_text[:3000]

    def _process_pdf(self, file_bytes: bytes, filename: str) -> Tuple[List[Document], str]:
        try:
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(file_bytes))
            pages = [page.extract_text() or "" for page in reader.pages]
            full_text = "\n\n".join(pages)
        except Exception:
            full_text = file_bytes.decode("utf-8", errors="ignore")
        return self._chunk_text(full_text, filename), full_text[:3000]

    def _process_text(self, file_bytes: bytes, filename: str) -> Tuple[List[Document], str]:
        full_text = file_bytes.decode("utf-8", errors="ignore")
        return self._chunk_text(full_text, filename), full_text[:3000]

    def _chunk_text(self, text: str, filename: str) -> List[Document]:
        chunks = self.splitter.create_documents(
            [text],
            metadatas=[{"source": filename}],
        )
        return chunks
