import os
import pickle
import numpy as np
from functools import lru_cache
from typing import Optional, List, Dict, Any

from fastapi import FastAPI, Request, HTTPException, Body
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from dotenv import load_dotenv

# RAG & AI
from sentence_transformers import SentenceTransformer
import openai
import anthropic
import google.generativeai as genai

# Import definitions from reader3
from reader3 import Book, BookMetadata, ChapterContent, TOCEntry

# Load Environment Variables
load_dotenv()

app = FastAPI()
templates = Jinja2Templates(directory="templates")
BOOKS_DIR = "."

# --- AI Clients Setup ---

class AIClient:
    def __init__(self):
        self.clients = {}
        
        # Load OpenAI
        if os.getenv("OPENAI_API_KEY"):
            try:
                self.clients["openai"] = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
            except Exception as e:
                print(f"Failed to load OpenAI: {e}")

        # Load Anthropic
        if os.getenv("ANTHROPIC_API_KEY"):
            try:
                self.clients["anthropic"] = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
            except Exception as e:
                print(f"Failed to load Anthropic: {e}")

        # Load Google
        if os.getenv("GOOGLE_API_KEY"):
            try:
                genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
                self.clients["google"] = genai.GenerativeModel('gemini-1.5-flash')
            except Exception as e:
                print(f"Failed to load Google: {e}")

    def get_available_models(self) -> List[str]:
        """Returns a list of model IDs based on available keys."""
        models = []
        if "openai" in self.clients:
            models.append("gpt-4o-mini")
        if "anthropic" in self.clients:
            models.append("claude-3-haiku")
        if "google" in self.clients:
            models.append("gemini-1.5-flash")
        
        if not models:
            models.append("No API Keys Found")
            
        return models

    def chat(self, messages: List[Dict[str, str]], model_id: str) -> str:
        """Routes the chat request to the correct provider."""
        
        try:
            # 1. OpenAI Handler
            if "gpt" in model_id and "openai" in self.clients:
                response = self.clients["openai"].chat.completions.create(
                    model=model_id,
                    messages=messages
                )
                return response.choices[0].message.content
            
            # 2. Anthropic Handler
            elif "claude" in model_id and "anthropic" in self.clients:
                # Convert standard messages to Anthropic format
                system_msg = next((m['content'] for m in messages if m['role'] == 'system'), "")
                user_msgs = [m for m in messages if m['role'] != 'system']
                
                response = self.clients["anthropic"].messages.create(
                    model="claude-3-haiku-20240307", # Map generic ID to specific version if needed
                    max_tokens=1024,
                    system=system_msg,
                    messages=user_msgs
                )
                return response.content[0].text
                
            # 3. Google Handler
            elif "gemini" in model_id and "google" in self.clients:
                prompt = "\n".join([f"{m['role']}: {m['content']}" for m in messages])
                response = self.clients["google"].generate_content(prompt)
                return response.text
                
            else:
                return f"Error: Model '{model_id}' is not configured or API key is missing."
                
        except Exception as e:
            return f"AI Provider Error: {str(e)}"

ai_client = AIClient()

# Embedding model for query processing
_embedder = None
def get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer('all-MiniLM-L6-v2')
    return _embedder

# --- Core Logic ---

@lru_cache(maxsize=10)
def load_book_cached(folder_name: str) -> Optional[Book]:
    file_path = os.path.join(BOOKS_DIR, folder_name, "book.pkl")
    if not os.path.exists(file_path): return None
    try:
        with open(file_path, "rb") as f: return pickle.load(f)
    except Exception as e:
        print(f"Error loading book {folder_name}: {e}")
        return None

def perform_vector_search(book: Book, query: str, top_k=3) -> List[str]:
    if not book.spine or book.spine[0].embedding is None:
        return []

    model = get_embedder()
    query_vec = model.encode([query])[0]
    
    book_matrix = np.array([ch.embedding for ch in book.spine if ch.embedding is not None])
    if len(book_matrix) == 0: return []
    
    scores = np.dot(book_matrix, query_vec) / (np.linalg.norm(book_matrix, axis=1) * np.linalg.norm(query_vec))
    top_indices = np.argsort(scores)[-top_k:][::-1]
    
    results = []
    for idx in top_indices:
        ch = book.spine[idx]
        results.append(f"[Section: {ch.title}]\n{ch.text[:1000]}...")
        
    return results

# --- Endpoints ---

@app.post("/api/chat")
async def chat_endpoint(payload: Dict[str, Any] = Body(...)):
    book_id = payload.get("book_id")
    message = payload.get("message")
    chapter_index = payload.get("chapter_index", 0)
    model_id = payload.get("model", "gpt-4o-mini") # Default
    
    book = load_book_cached(book_id)
    if not book:
        raise HTTPException(status_code=404, detail="Book not found")
        
    current_text = book.spine[chapter_index].text[:4000]
    rag_snippets = perform_vector_search(book, message)
    rag_text = "\n\n".join(rag_snippets)
    
    system_prompt = f"""You are an intelligent reading assistant. 
The user is reading "{book.metadata.title}".
    
CONTEXT FROM CURRENT CHAPTER:
{current_text}

RELEVANT EXCERPTS FROM OTHER PARTS OF BOOK:
{rag_text}

Answer the user's question based on the book's content. Be concise and helpful."""

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": message}
    ]
    
    response_text = ai_client.chat(messages, model_id)
    
    return JSONResponse({"reply": response_text})

# --- Standard Routes ---

@app.get("/", response_class=HTMLResponse)
async def library_view(request: Request):
    books = []
    if os.path.exists(BOOKS_DIR):
        for item in os.listdir(BOOKS_DIR):
            if item.endswith("_data") and os.path.isdir(item):
                book = load_book_cached(item)
                if book:
                    books.append({
                        "id": item,
                        "title": book.metadata.title,
                        "author": ", ".join(book.metadata.authors),
                        "chapters": len(book.spine)
                    })
    return templates.TemplateResponse("library.html", {"request": request, "books": books})

@app.get("/read/{book_id}", response_class=HTMLResponse)
async def redirect_to_first_chapter(book_id: str):
    return await read_chapter_impl(book_id=book_id, chapter_index=0)

# Helper for shared logic
async def read_chapter_impl(book_id: str, chapter_index: int, request: Request = None):
    # If request is None (called from redirect), we can't fully render template 
    # but the redirect endpoint actually just needs to call the logic.
    # Actually, simpler to just have the route handle it.
    pass 

@app.get("/read/{book_id}/{chapter_index}", response_class=HTMLResponse)
async def read_chapter(request: Request, book_id: str, chapter_index: int):
    book = load_book_cached(book_id)
    if not book: raise HTTPException(status_code=404, detail="Book not found")
    
    idx = max(0, min(chapter_index, len(book.spine) - 1))
    current_chapter = book.spine[idx]
    
    prev_idx = idx - 1 if idx > 0 else None
    next_idx = idx + 1 if idx < len(book.spine) - 1 else None
    
    # NEW: Get available models to pass to template
    available_models = ai_client.get_available_models()

    return templates.TemplateResponse("reader.html", {
        "request": request,
        "book": book,
        "current_chapter": current_chapter,
        "chapter_index": idx,
        "book_id": book_id,
        "prev_idx": prev_idx,
        "next_idx": next_idx,
        "available_models": available_models # Pass to frontend
    })

@app.get("/read/{book_id}/images/{image_name}")
async def serve_image(book_id: str, image_name: str):
    safe_book = os.path.basename(book_id)
    safe_img = os.path.basename(image_name)
    path = os.path.join(BOOKS_DIR, safe_book, "images", safe_img)
    if os.path.exists(path): return FileResponse(path)
    raise HTTPException(status_code=404)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8123)