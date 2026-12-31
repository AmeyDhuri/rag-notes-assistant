# RAG Notes Assistant

A FastAPI web application that answers questions about your own text notes using Retrieval-Augmented Generation (RAG) with ChromaDB and Gemini.

Upload a notes file, ask a question, and see the answer alongside the paragraphs it was retrieved from.

---

## Project Demo

https://github.com/user-attachments/assets/8de79987-0dc1-43f7-a068-d405b05c61a5


The demo shows:

1. Signing up and uploading a notes file
2. Asking a question and viewing the retrieved paragraphs
3. A question the notes don't cover
4. A second user who can't access the first user's notes

---

## Why this project

A language model on its own doesn't know what is in your notes. This project retrieves the closest paragraphs first and passes them to Gemini with the question. The answer is split into **From your notes** and **General knowledge**, so you can tell where the information came from.

---

## Features

### Authentication
- User signup, login and logout
- Argon2 password hashing
- Session-based authentication

### Notes Management
- Upload UTF-8 `.txt` files up to 1 MB
- Replace or delete your notes
- Previous notes are kept if a replacement fails
- Each user's notes are stored in a separate ChromaDB collection

### Question Answering
- Semantic search over your notes
- Up to 3 matching paragraphs, shown with their distances
- Matches with a distance above 1.2 are ignored
- Two-part answers: notes and general knowledge

### Security
- CSRF protection on form submissions
- SameSite=Lax session cookies
- Upload type, size and chunk limits
- API keys loaded from `.env`

---

## Tech Stack

| Layer | Technology |
|---|---|
| Backend | Python, FastAPI, Uvicorn |
| Auth | Starlette sessions, pwdlib (Argon2) |
| User Database | SQLite |
| Vector Database | ChromaDB (default embedding model) |
| AI | Gemini API (`gemini-3.5-flash-lite`) |
| Frontend | HTML, CSS, JavaScript, Jinja2 |
| Testing | pytest |

---

## Architecture

```
Upload (.txt)  ──►  Validation  ──►  Chunking  ──►  ChromaDB (per user)

Question  ──►  Retrieval (ChromaDB)  ──►  Distance Cutoff
                                               │
                                               ▼
                         Question + Matching Paragraphs  ──►  Gemini
                                                                │
                                                                ▼
                                                             Answer
```

---

## Project Structure

```
rag-notes-assistant/
│
├── templates/
│   ├── ask.html
│   ├── base.html
│   ├── login.html
│   └── signup.html
│
├── tests/
│   ├── conftest.py
│   └── test_web.py
│
├── app.py             # web app: accounts, uploads, questions
├── rag.py             # retrieval, Gemini answer, terminal version
├── notes.txt          # sample notes for the terminal version
└── requirements.txt
```

---

## Getting Started

### 1. Clone the repository
```bash
git clone https://github.com/AmeyDhuri/rag-notes-assistant.git
cd rag-notes-assistant
```

### 2. Create a virtual environment
```bash
python -m venv myvenv
```

Activate it:

**Windows**
```bash
myvenv\Scripts\activate
```

**Linux / Mac**
```bash
source myvenv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure environment variables
Create a `.env` file in the project root:
```env
GEMINI_API_KEY=your_gemini_api_key
SECRET_KEY=your_secret_key
```

Generate a secret key with:
```bash
python -c "import secrets; print(secrets.token_hex(32))"
```

### 5. Start the application
```bash
uvicorn app:app --reload
```
Then open `http://127.0.0.1:8000`, sign up, log in and upload your notes.

The first indexing run downloads the embedding model (about 80 MB).

### Terminal version
Reads `notes.txt` and needs only `GEMINI_API_KEY`:
```bash
python rag.py
```
Type `quit` to exit.

### Run tests
```bash
python -m pytest
```

---

## Routes Overview

| Route | Method | Purpose |
|---|---|---|
| `/signup`, `/login` | GET, POST | Create an account and sign in |
| `/logout` | POST | End the session |
| `/`, `/ask` | GET | Question page |
| `/ask` | POST | Ask a question |
| `/notes/upload` | POST | Upload or replace notes |
| `/notes/delete` | POST | Delete notes |

---

## Limitations

- Questions and matching note text are sent to Gemini. On the free tier, Google may use them to improve its products, so don't upload private data.
- General knowledge answers are not verified and can be wrong.
- Built for local use: there is no rate limiting or login attempt limit.

---

## Roadmap

- [ ] PDF and DOCX uploads
- [ ] Multiple note files per user
- [ ] Login attempt and request limits
- [ ] Deployment with HTTPS

---

## Author

**Amey Dhuri**
GitHub: [@AmeyDhuri](https://github.com/AmeyDhuri)
