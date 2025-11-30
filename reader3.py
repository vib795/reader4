"""
Parses EPUB, PDF, and DOCX files.
Generates Vector Embeddings for RAG (Retrieval Augmented Generation).
"""

import os
import sys
import pickle
import shutil
from dataclasses import dataclass, field
from typing import List, Dict, Optional
from datetime import datetime
from urllib.parse import unquote

# Document Processing
import ebooklib
from ebooklib import epub
from bs4 import BeautifulSoup, Comment
import fitz  # PyMuPDF
import mammoth

# AI / Embeddings
from sentence_transformers import SentenceTransformer
import numpy as np

# --- Data structures ---

@dataclass
class ChapterContent:
    """Represents a section of content (Spine Item)."""
    id: str
    href: str
    title: str
    content: str
    text: str
    order: int
    embedding: Optional[np.ndarray] = None # Vector representation of this chapter

@dataclass
class TOCEntry:
    title: str
    href: str
    file_href: str
    anchor: str
    children: List['TOCEntry'] = field(default_factory=list)

@dataclass
class BookMetadata:
    title: str
    language: str = "en"
    authors: List[str] = field(default_factory=list)
    description: Optional[str] = None
    publisher: Optional[str] = None
    date: Optional[str] = None

@dataclass
class Book:
    metadata: BookMetadata
    spine: List[ChapterContent]
    toc: List[TOCEntry]
    images: Dict[str, str]
    source_file: str
    processed_at: str
    version: str = "3.2"

# --- Embedding Engine ---

# Load model once at module level to avoid reloading for every file if used as library
embedding_model = None

def get_embedding_model():
    global embedding_model
    if embedding_model is None:
        print("Loading embedding model (all-MiniLM-L6-v2)...")
        embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
    return embedding_model

def generate_embeddings_for_book(book: Book):
    """
    Generates vector embeddings for every chapter text.
    This allows us to search the book later.
    """
    model = get_embedding_model()
    print("Generating memory indices for RAG...")
    
    texts = [ch.text[:2000] for ch in book.spine] # Truncate massive chapters for speed
    
    # Batch encode
    embeddings = model.encode(texts, show_progress_bar=True)
    
    for i, chapter in enumerate(book.spine):
        chapter.embedding = embeddings[i]

# --- Utilities ---

def clean_html_content(soup: BeautifulSoup) -> BeautifulSoup:
    for tag in soup(['script', 'style', 'iframe', 'video', 'nav', 'form', 'button']):
        tag.decompose()
    for comment in soup.find_all(string=lambda text: isinstance(text, Comment)):
        comment.extract()
    return soup

def extract_plain_text(soup: BeautifulSoup) -> str:
    text = soup.get_text(separator=' ')
    return ' '.join(text.split())

# --- PDF Processing ---

def process_pdf(pdf_path: str, output_dir: str) -> Book:
    print(f"Processing PDF: {pdf_path}...")
    doc = fitz.open(pdf_path)
    
    meta = doc.metadata
    metadata = BookMetadata(
        title=meta.get('title') or os.path.basename(pdf_path),
        authors=[meta.get('author')] if meta.get('author') else [],
        description=meta.get('subject'),
    )

    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(os.path.join(output_dir, 'images'), exist_ok=True)

    spine = []
    print(f"Extracting {len(doc)} pages...")
    
    for i, page in enumerate(doc):
        raw_html = page.get_text("html")
        soup = BeautifulSoup(raw_html, 'html.parser')
        
        for tag in soup(['script', 'iframe', 'object']):
            tag.decompose()
            
        chapter = ChapterContent(
            id=f"page_{i}",
            href=f"page_{i}.html",
            title=f"Page {i+1}",
            content=str(soup),
            text=extract_plain_text(soup),
            order=i
        )
        spine.append(chapter)

    toc_structure = []
    for level, title, page_num in doc.get_toc():
        p_idx = page_num - 1
        if 0 <= p_idx < len(spine):
            toc_structure.append(TOCEntry(title, f"page_{p_idx}.html", f"page_{p_idx}.html", ""))

    if not toc_structure:
        for i in range(0, len(spine), 10):
            toc_structure.append(TOCEntry(f"Page {i+1}", f"page_{i}.html", f"page_{i}.html", ""))

    return Book(metadata, spine, toc_structure, {}, os.path.basename(pdf_path), datetime.now().isoformat())

# --- DOCX Processing ---

def process_docx(docx_path: str, output_dir: str) -> Book:
    print(f"Processing DOCX: {docx_path}...")
    with open(docx_path, "rb") as docx_file:
        result = mammoth.convert_to_html(docx_file)
        html_content = result.value

    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(os.path.join(output_dir, 'images'), exist_ok=True)

    metadata = BookMetadata(title=os.path.basename(docx_path).replace('.docx', ''))
    soup = clean_html_content(BeautifulSoup(html_content, 'html.parser'))
    
    chapter = ChapterContent("doc_body", "document.html", "Full Document", str(soup), extract_plain_text(soup), 0)
    
    return Book(metadata, [chapter], [TOCEntry("Start", "document.html", "document.html", "")], {}, os.path.basename(docx_path), datetime.now().isoformat())

# --- EPUB Processing ---

def parse_toc_recursive(toc_list) -> List[TOCEntry]:
    result = []
    for item in toc_list:
        if isinstance(item, tuple):
            section, children = item
            entry = TOCEntry(section.title, section.href, section.href.split('#')[0], section.href.split('#')[1] if '#' in section.href else "", parse_toc_recursive(children))
            result.append(entry)
        elif isinstance(item, epub.Link) or isinstance(item, epub.Section):
            entry = TOCEntry(item.title, item.href, item.href.split('#')[0], item.href.split('#')[1] if '#' in item.href else "")
            result.append(entry)
    return result

def process_epub(epub_path: str, output_dir: str) -> Book:
    print(f"Processing EPUB: {epub_path}...")
    book = epub.read_epub(epub_path)
    
    def get_meta(key):
        data = book.get_metadata('DC', key)
        return data[0][0] if data else None
    
    metadata = BookMetadata(
        title=get_meta('title') or "Untitled",
        authors=[x[0] for x in book.get_metadata('DC', 'creator')] or [],
        description=get_meta('description')
    )

    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    images_dir = os.path.join(output_dir, 'images')
    os.makedirs(images_dir, exist_ok=True)

    image_map = {}
    for item in book.get_items():
        if item.get_type() == ebooklib.ITEM_IMAGE:
            safe_fname = "".join([c for c in os.path.basename(item.get_name()) if c.isalpha() or c.isdigit() or c in '._-']).strip()
            with open(os.path.join(images_dir, safe_fname), 'wb') as f:
                f.write(item.get_content())
            image_map[item.get_name()] = f"images/{safe_fname}"

    toc_structure = parse_toc_recursive(book.toc)
    spine_chapters = []
    
    for i, spine_item in enumerate(book.spine):
        item_id, _ = spine_item
        item = book.get_item_with_id(item_id)
        if not item or item.get_type() != ebooklib.ITEM_DOCUMENT: continue
            
        soup = clean_html_content(BeautifulSoup(item.get_content().decode('utf-8', errors='ignore'), 'html.parser'))
        for img in soup.find_all('img'):
            src = unquote(img.get('src', ''))
            fname = os.path.basename(src)
            if src in image_map: img['src'] = image_map[src]
            elif fname in image_map: img['src'] = image_map[fname]

        spine_chapters.append(ChapterContent(
            id=item_id, href=item.get_name(), title=f"Section {i+1}", 
            content="".join([str(x) for x in soup.find('body').contents]) if soup.find('body') else str(soup), 
            text=extract_plain_text(soup), order=i
        ))

    return Book(metadata, spine_chapters, toc_structure, image_map, os.path.basename(epub_path), datetime.now().isoformat())

# --- Main ---

def save_to_pickle(book: Book, output_dir: str):
    p_path = os.path.join(output_dir, 'book.pkl')
    with open(p_path, 'wb') as f:
        pickle.dump(book, f)
    print(f"Saved structured data to {p_path}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python reader3.py <file>")
        sys.exit(1)

    input_file = sys.argv[1]
    assert os.path.exists(input_file), "File not found."
    
    filename = os.path.basename(input_file)
    name, ext = os.path.splitext(filename)
    
    # FIX: Use Current Working Directory
    out_dir = os.path.join(os.getcwd(), f"{name}_data")
    
    if ext.lower() == ".epub": book_obj = process_epub(input_file, out_dir)
    elif ext.lower() == ".pdf": book_obj = process_pdf(input_file, out_dir)
    elif ext.lower() == ".docx": book_obj = process_docx(input_file, out_dir)
    else: 
        print(f"Unsupported: {ext}")
        sys.exit(1)

    # Generate RAG Memory
    generate_embeddings_for_book(book_obj)
    save_to_pickle(book_obj, out_dir)
    
    print("\n--- Summary ---")
    print(f"Title: {book_obj.metadata.title}")
    print(f"Ready for AI: Yes")