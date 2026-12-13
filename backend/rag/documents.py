import re
import unicodedata
from io import BytesIO
from pathlib import PurePath

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

MAX_BYTES = 8 * 1024 * 1024
MAX_PAGES = 100
MAX_CHARS = 250_000
MAX_CHUNKS = 500
SPLITTER = RecursiveCharacterTextSplitter(
    chunk_size=900, chunk_overlap=150, separators=["\n\n", "\n", "。", ". ", " ", ""],
)


class DocumentError(Exception):
    pass


def validate_upload(name: str, data: bytes) -> str:
    if not 1 <= len(name) <= 180 or any(char in "/\\:" or not char.isprintable() for char in name):
        raise DocumentError("invalid_filename")
    suffix = PurePath(name).suffix.lower()
    if suffix not in {".pdf", ".txt"}:
        raise DocumentError("unsupported_format")
    if not data:
        raise DocumentError("empty_document")
    if suffix == ".pdf" and not data.startswith(b"%PDF-"):
        raise DocumentError("invalid_pdf")
    if suffix == ".txt" and data.startswith(b"%PDF-"):
        raise DocumentError("invalid_text")
    return suffix


def clean(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    return re.sub(r"\n{3,}", "\n\n", re.sub(r"[^\S\n]+", " ", text)).strip()


def extract(name: str, data: bytes) -> list[Document]:
    suffix = validate_upload(name, data)
    if suffix == ".txt":
        try:
            encoding = "utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
            text = data.decode(encoding)
        except UnicodeError:
            raise DocumentError("invalid_text") from None
        if any(not char.isprintable() and char not in "\r\n\t" for char in text):
            raise DocumentError("invalid_text")
        pages = [Document(page_content=clean(text))]
    else:
        try:
            reader = PdfReader(BytesIO(data))
            if reader.is_encrypted:
                raise DocumentError("encrypted_pdf")
            if len(reader.pages) > MAX_PAGES:
                raise DocumentError("document_too_large")
            pages, chars = [], 0
            for number, page in enumerate(reader.pages, start=1):
                text = clean(page.extract_text() or "")
                chars += len(text)
                if chars > MAX_CHARS:
                    raise DocumentError("document_too_large")
                if text:
                    pages.append(Document(page_content=text, metadata={"page": number}))
        except DocumentError:
            raise
        except Exception:
            raise DocumentError("invalid_pdf") from None
        if not pages:
            raise DocumentError("no_extractable_text")
    if not any(page.page_content for page in pages):
        raise DocumentError("empty_document")
    if sum(len(page.page_content) for page in pages) > MAX_CHARS:
        raise DocumentError("document_too_large")
    return pages


def chunks_from_upload(name: str, data: bytes) -> list[Document]:
    chunks = SPLITTER.split_documents(extract(name, data))
    if len(chunks) > MAX_CHUNKS:
        raise DocumentError("too_many_chunks")
    return chunks
