# Reader 4 - [based off reader 3](https://github.com/karpathy/reader3)
# !!! This is based of off the project at: [reader3](https://github.com/karpathy/reader3)!!!

![reader3](reader3.png)

A lightweight, self-hosted reader for EPUB, PDF, and DOCX files. This project has been evolved into an AI-Enhanced Reading Companion. It doesn't just display text; it indexes your books into a local vector database (RAG) so you can chat with an AI about what you are reading.

The AI has "memory" of the entire book and "sight" of the chapter you are currently reading, allowing for deep, context-aware discussions.

## Features
- Multi-Format Support: Reads .epub, .pdf, and .docx files.
- AI Chat Integration: Built-in chat interface to talk to your books.
- RAG Memory: Uses local vector embeddings (all-MiniLM-L6-v2) to retrieve relevant plot points from across the entire book to answer your questions.
- Model Agnostic: Supports OpenAI (GPT-4o), Anthropic (Claude 3), and Google (Gemini 1.5).
- Model Switching: Switch between available AI models directly from the reading interface.
- Self-Hosted: Runs locally on your machine.

## Setup

The project uses [uv](https://docs.astral.sh/uv/). So for example, download [Dracula EPUB3](https://www.gutenberg.org/ebooks/345) to this directory as `dracula.epub`, then:

Install Dependencies 
```bash 
uv sync
```

Configure API Keys
```bash
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...
GOOGLE_API_KEY=AIza...
```

## Usage
1. Process a book 
Run the ingestion script on your file. This parses the content and generates the vector embeddings (memory) for the AI.
    ```bash
    uv run reader3.py dracula.epub
    ```

    This creates the directory `dracula_data`, which registers the book to your local library. We can then run the server:

2. Run the server 
    ```bash
    uv run server.py
    ```
3. Read and chat <br/>
    Visit http://localhost:8123.
    - Click on a book to start reading.
    - Click the 💬 icon in the bottom-right corner to open the AI Assistant.
    - Use the dropdown in the chat header to switch between models (e.g., GPT vs Claude) if you have multiple keys configured.

## Warnings and Info:
### Hugging Face Tokenizers Warning
```plaintext
huggingface/tokenizers: The current process just got forked... Disabling parallelism to avoid deadlocks...
```
- What it means: The sentence-transformers library (used for your RAG memory) uses a tokenizer that tries to run in parallel to be fast. However, Python web servers (like Uvicorn) often "fork" (clone) themselves to handle requests. When you fork a process that is already running parallel threads, it can sometimes cause issues, so the library safely turns off parallelism.

- Concern Level: Low. It is a warning, not an error. Your app will work fine, just slightly slower at generating embeddings (which happens rarely in the server anyway).

- To fix it (Optional): You can silence this by setting an environment variable in your terminal before running the server:
    ```bash
    export TOKENIZERS_PARALLELISM=false
    uv run server.py
    ```

## License

[MIT](LICENSE)