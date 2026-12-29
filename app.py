import os
import re
import secrets
import sqlite3
import uuid
from contextlib import asynccontextmanager, closing
from pathlib import Path

import chromadb
import httpx2
from dotenv import load_dotenv
from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, PlainTextResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from google import genai
from google.genai import errors
from pwdlib import PasswordHash
from pwdlib.hashers.argon2 import Argon2Hasher
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser
from starlette.middleware.sessions import SessionMiddleware

from rag import generate_answer, retrieve_matches


BASE_DIR = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))
password_hash = PasswordHash((Argon2Hasher(),))
MAX_UPLOAD_BYTES = 1024 * 1024
MAX_UPLOAD_REQUEST_BYTES = MAX_UPLOAD_BYTES + 64 * 1024
MAX_CHUNK_CHARS = 800
MAX_CHUNKS = 1500
UPLOAD_READ_SIZE = 64 * 1024


class UploadRequestSizeLimitMiddleware:
    def __init__(self, app, max_body_bytes):
        self.app = app
        self.max_body_bytes = max_body_bytes

    async def __call__(self, scope, receive, send):
        if (
            scope["type"] != "http"
            or scope["method"] != "POST"
            or scope["path"] != "/notes/upload"
        ):
            await self.app(scope, receive, send)
            return

        content_length = next(
            (
                value
                for name, value in scope.get("headers", [])
                if name.lower() == b"content-length"
            ),
            None,
        )
        if content_length is not None:
            try:
                declared_length = int(content_length)
            except ValueError:
                response = PlainTextResponse("Invalid request size.", status_code=400)
                await response(scope, receive, send)
                return
            if declared_length > self.max_body_bytes:
                response = PlainTextResponse(
                    "Upload request is too large.", status_code=413
                )
                await response(scope, receive, send)
                return

        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            if message["type"] != "http.request":
                continue
            body.extend(message.get("body", b""))
            if len(body) > self.max_body_bytes:
                response = PlainTextResponse(
                    "Upload request is too large.", status_code=413
                )
                await response(scope, receive, send)
                return
            if not message.get("more_body", False):
                break

        request_body = bytes(body)
        body_sent = False

        async def replay_receive():
            nonlocal body_sent
            if not body_sent:
                body_sent = True
                return {
                    "type": "http.request",
                    "body": request_body,
                    "more_body": False,
                }
            return await receive()

        await self.app(scope, replay_receive, send)


class UploadValidationError(ValueError):
    def __init__(self, message, status_code=400):
        super().__init__(message)
        self.status_code = status_code


class NotesIndexingError(Exception):
    pass


class InMemoryMultiPartParser(MultiPartParser):
    spool_max_size = MAX_UPLOAD_REQUEST_BYTES


def chunk_notes(text):
    chunks = []

    def add_chunk(chunk):
        normalized = chunk.strip()
        if not normalized:
            return
        if len(normalized) > MAX_CHUNK_CHARS:
            raise RuntimeError("Internal note chunk exceeded its configured limit.")
        chunks.append(normalized)
        if len(chunks) > MAX_CHUNKS:
            raise UploadValidationError(
                f"Notes exceed the {MAX_CHUNKS:,}-chunk limit. Shorten the file and upload it again."
            )

    def split_long_paragraph(paragraph):
        result = []
        current = ""

        def append_current():
            nonlocal current
            if current:
                result.append(current)
                current = ""

        sentences = re.split(r"(?<=[.!?])\s+", paragraph)
        for sentence in sentences:
            if len(sentence) <= MAX_CHUNK_CHARS:
                candidate = f"{current} {sentence}".strip() if current else sentence
                if len(candidate) <= MAX_CHUNK_CHARS:
                    current = candidate
                else:
                    append_current()
                    current = sentence
                continue

            append_current()
            for word in sentence.split():
                if len(word) > MAX_CHUNK_CHARS:
                    append_current()
                    for start in range(0, len(word), MAX_CHUNK_CHARS):
                        result.append(word[start : start + MAX_CHUNK_CHARS])
                    continue
                candidate = f"{current} {word}".strip() if current else word
                if len(candidate) <= MAX_CHUNK_CHARS:
                    current = candidate
                else:
                    append_current()
                    current = word
        append_current()
        return result

    for paragraph in re.split(r"\n\s*\n", text.strip()):
        clean_paragraph = paragraph.strip()
        if not clean_paragraph:
            continue
        pieces = (
            [clean_paragraph]
            if len(clean_paragraph) <= MAX_CHUNK_CHARS
            else split_long_paragraph(clean_paragraph)
        )
        for piece in pieces:
            add_chunk(piece)
    if not chunks:
        raise UploadValidationError("The notes file is empty.")
    return chunks


async def read_notes_upload(upload):
    filename = upload.filename or ""
    if not filename.lower().endswith(".txt"):
        raise UploadValidationError("Choose a .txt file.")

    content = bytearray()
    while len(content) <= MAX_UPLOAD_BYTES:
        remaining = MAX_UPLOAD_BYTES + 1 - len(content)
        part = await upload.read(min(UPLOAD_READ_SIZE, remaining))
        if not part:
            break
        content.extend(part)
        if len(content) > MAX_UPLOAD_BYTES:
            raise UploadValidationError(
                "The file must be 1 MiB or smaller.", status_code=413
            )
    if not content:
        raise UploadValidationError("The notes file is empty.")

    try:
        text = bytes(content).decode("utf-8-sig").strip()
    except UnicodeDecodeError as error:
        raise UploadValidationError("The file must be valid UTF-8 text.") from error
    if not text:
        raise UploadValidationError("The notes file is empty.")
    return chunk_notes(text)


def active_collection_name(database_path, user_id):
    with closing(sqlite3.connect(database_path)) as connection:
        row = connection.execute(
            "SELECT collection_name FROM user_notes WHERE user_id = ?",
            (user_id,),
        ).fetchone()
    return row[0] if row else None


def replace_user_collection(database_path, vector_client, user_id, chunks):
    new_name = f"notes-user-{user_id}-{uuid.uuid4().hex}"
    new_collection = None
    try:
        new_collection = vector_client.create_collection(name=new_name)
        new_collection.add(
            documents=chunks,
            ids=[str(index) for index in range(len(chunks))],
        )
    except Exception as error:
        if new_collection is not None:
            vector_client.delete_collection(name=new_name)
        raise NotesIndexingError("Could not index the uploaded notes.") from error

    try:
        with closing(sqlite3.connect(database_path)) as connection:
            connection.execute("BEGIN IMMEDIATE")
            old_row = connection.execute(
                "SELECT collection_name FROM user_notes WHERE user_id = ?",
                (user_id,),
            ).fetchone()
            if old_row:
                connection.execute(
                    "UPDATE user_notes SET collection_name = ? WHERE user_id = ?",
                    (new_name, user_id),
                )
            else:
                connection.execute(
                    "INSERT INTO user_notes (user_id, collection_name) VALUES (?, ?)",
                    (user_id, new_name),
                )
            connection.commit()
    except Exception:
        vector_client.delete_collection(name=new_name)
        raise

    old_name = old_row[0] if old_row else None
    if old_name:
        vector_client.delete_collection(name=old_name)


def delete_user_collection(database_path, vector_client, user_id):
    old_name = active_collection_name(database_path, user_id)
    if old_name:
        vector_client.delete_collection(name=old_name)
        with closing(sqlite3.connect(database_path)) as connection:
            connection.execute(
                "DELETE FROM user_notes WHERE user_id = ?",
                (user_id,),
            )
            connection.commit()
    return old_name is not None


def create_app(
    *,
    database_path=BASE_DIR / "chroma_db",
    users_database_path=BASE_DIR / "users.db",
    secret_key=None,
    vector_client=None,
    gemini_client=None,
):
    load_dotenv(dotenv_path=BASE_DIR / ".env")
    resolved_secret_key = secret_key or os.getenv("SECRET_KEY")
    if not resolved_secret_key:
        raise RuntimeError("Missing SECRET_KEY in .env.")

    @asynccontextmanager
    async def lifespan(application):
        load_dotenv(dotenv_path=BASE_DIR / ".env")
        initialize_users_database(Path(users_database_path))
        if application.state.vector_client is None:
            application.state.vector_client = chromadb.PersistentClient(
                path=str(database_path)
            )
        if application.state.gemini_client is None:
            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise RuntimeError("Missing GEMINI_API_KEY in .env.")
            application.state.gemini_client = genai.Client(api_key=api_key)
        yield

    application = FastAPI(lifespan=lifespan)
    application.add_middleware(
        SessionMiddleware,
        secret_key=resolved_secret_key,
        same_site="lax",
    )
    application.add_middleware(
        UploadRequestSizeLimitMiddleware,
        max_body_bytes=MAX_UPLOAD_REQUEST_BYTES,
    )
    application.state.vector_client = vector_client
    application.state.gemini_client = gemini_client
    application.state.users_database_path = Path(users_database_path)

    @application.get("/", response_class=HTMLResponse)
    @application.get("/ask", response_class=HTMLResponse)
    def question_page(request: Request):
        user_id = request.session.get("user_id")
        return render_page(
            request,
            "ask.html",
            {
                "question": "",
                "matches": [],
                "answer": None,
                "error": None,
                "is_authenticated": user_id is not None,
                "notes_available": bool(
                    user_id
                    and active_collection_name(
                        request.app.state.users_database_path, user_id
                    )
                ),
            },
        )

    @application.post("/ask", response_class=HTMLResponse)
    def ask(
        request: Request,
        question: str = Form(...),
        submitted_csrf_token: str = Form("", alias="csrf_token"),
    ):
        verify_csrf_token(request, submitted_csrf_token)
        if not request.session.get("user_id"):
            return RedirectResponse("/login", status_code=303)

        user_id = request.session["user_id"]
        collection_name = active_collection_name(
            request.app.state.users_database_path, user_id
        )
        if not collection_name:
            return render_page(
                request,
                "ask.html",
                {
                    "question": question,
                    "matches": [],
                    "answer": None,
                    "error": "Upload a notes file before asking a question.",
                    "is_authenticated": True,
                    "notes_available": False,
                },
                status_code=400,
            )

        cleaned_question = question.strip()
        if not cleaned_question:
            return render_page(
                request,
                "ask.html",
                {
                    "question": question,
                    "matches": [],
                    "answer": None,
                    "error": "Please enter a question.",
                    "is_authenticated": True,
                    "notes_available": True,
                },
                status_code=400,
            )
        if len(question) > 500:
            return render_page(
                request,
                "ask.html",
                {
                    "question": question,
                    "matches": [],
                    "answer": None,
                    "error": "Questions must be 500 characters or fewer.",
                    "is_authenticated": True,
                    "notes_available": True,
                },
                status_code=400,
            )

        collection = request.app.state.vector_client.get_collection(
            name=collection_name
        )
        matches = retrieve_matches(cleaned_question, collection)
        try:
            answer = generate_answer(
                cleaned_question, matches, request.app.state.gemini_client
            )
        except (errors.APIError, httpx2.HTTPError):
            return render_page(
                request,
                "ask.html",
                {
                    "question": question,
                    "matches": matches,
                    "answer": None,
                    "error": "The answer service is unavailable. Please try again.",
                    "is_authenticated": True,
                    "notes_available": True,
                },
                status_code=503,
            )

        return render_page(
            request,
            "ask.html",
            {
                "question": question,
                "matches": matches,
                "answer": answer,
                "error": None,
                "is_authenticated": True,
                "notes_available": True,
            },
        )

    @application.post("/notes/upload", response_class=HTMLResponse)
    async def upload_notes(request: Request):
        if not request.session.get("user_id"):
            return RedirectResponse("/login", status_code=303)

        user_id = request.session["user_id"]
        try:
            content_type = request.headers.get("content-type", "")
            media_type = content_type.partition(";")[0].strip().lower()
            if media_type != "multipart/form-data":
                raise UploadValidationError(
                    "Submit a .txt file using the upload form."
                )
            parser = InMemoryMultiPartParser(
                request.headers,
                request.stream(),
                max_files=1,
                max_fields=1,
            )
            form = await parser.parse()
            try:
                verify_csrf_token(
                    request,
                    form.get("csrf_token")
                    if isinstance(form.get("csrf_token"), str)
                    else "",
                )
                upload = form.get("file")
                if not isinstance(upload, UploadFile):
                    raise UploadValidationError("Choose a .txt file.")
                chunks = await read_notes_upload(upload)
            finally:
                await form.close()
        except UploadValidationError as error:
            return render_page(
                request,
                "ask.html",
                {
                    "question": "",
                    "matches": [],
                    "answer": None,
                    "error": str(error),
                    "is_authenticated": True,
                    "notes_available": bool(
                        active_collection_name(
                            request.app.state.users_database_path, user_id
                        )
                    ),
                },
                status_code=error.status_code,
            )
        except MultiPartException:
            return render_page(
                request,
                "ask.html",
                {
                    "question": "",
                    "matches": [],
                    "answer": None,
                    "error": "The upload form is invalid. Choose one .txt file and try again.",
                    "is_authenticated": True,
                    "notes_available": bool(
                        active_collection_name(
                            request.app.state.users_database_path, user_id
                        )
                    ),
                },
                status_code=400,
            )

        try:
            replace_user_collection(
                request.app.state.users_database_path,
                request.app.state.vector_client,
                user_id,
                chunks,
            )
        except NotesIndexingError:
            return render_page(
                request,
                "ask.html",
                {
                    "question": "",
                    "matches": [],
                    "answer": None,
                    "error": "Could not index the new notes. Your previous notes are unchanged.",
                    "is_authenticated": True,
                    "notes_available": bool(
                        active_collection_name(
                            request.app.state.users_database_path, user_id
                        )
                    ),
                },
                status_code=503,
            )
        return RedirectResponse("/ask", status_code=303)

    @application.post("/notes/delete")
    def delete_notes(
        request: Request,
        submitted_csrf_token: str = Form("", alias="csrf_token"),
    ):
        verify_csrf_token(request, submitted_csrf_token)
        if not request.session.get("user_id"):
            return RedirectResponse("/login", status_code=303)
        deleted = delete_user_collection(
            request.app.state.users_database_path,
            request.app.state.vector_client,
            request.session["user_id"],
        )
        return render_page(
            request,
            "ask.html",
            {
                "question": "",
                "matches": [],
                "answer": None,
                "error": None,
                "notice": "Your notes were deleted."
                if deleted
                else "You do not have notes to delete.",
                "is_authenticated": True,
                "notes_available": False,
            },
        )

    @application.get("/signup", response_class=HTMLResponse)
    def signup_page(request: Request):
        return render_page(
            request, "signup.html", {"username_value": "", "error": None}
        )

    @application.post("/signup", response_class=HTMLResponse)
    def signup(
        request: Request,
        username: str = Form(...),
        password: str = Form(...),
        submitted_csrf_token: str = Form("", alias="csrf_token"),
    ):
        verify_csrf_token(request, submitted_csrf_token)
        clean_username = username.strip()
        if len(password) < 8:
            return render_page(
                request,
                "signup.html",
                {
                    "username_value": clean_username,
                    "error": "Password must be at least 8 characters.",
                },
                status_code=400,
            )
        if not clean_username:
            return render_page(
                request,
                "signup.html",
                {"username_value": "", "error": "Username is required."},
                status_code=400,
            )

        try:
            with closing(
                sqlite3.connect(request.app.state.users_database_path)
            ) as connection:
                connection.execute(
                    "INSERT INTO users (username, password_hash) VALUES (?, ?)",
                    (clean_username, password_hash.hash(password)),
                )
                connection.commit()
        except sqlite3.IntegrityError as error:
            if "UNIQUE constraint failed: users.username" not in str(error):
                raise
            return render_page(
                request,
                "signup.html",
                {
                    "username_value": clean_username,
                    "error": "That username is already taken.",
                },
                status_code=409,
            )

        return RedirectResponse("/login", status_code=303)

    @application.get("/login", response_class=HTMLResponse)
    def login_page(request: Request):
        return render_page(
            request, "login.html", {"username_value": "", "error": None}
        )

    @application.post("/login", response_class=HTMLResponse)
    def login(
        request: Request,
        username: str = Form(...),
        password: str = Form(...),
        submitted_csrf_token: str = Form("", alias="csrf_token"),
    ):
        verify_csrf_token(request, submitted_csrf_token)
        clean_username = username.strip()
        with closing(
            sqlite3.connect(request.app.state.users_database_path)
        ) as connection:
            user = connection.execute(
                "SELECT id, password_hash FROM users WHERE username = ?",
                (clean_username,),
            ).fetchone()

        invalid_credentials = "Invalid username or password."
        if user is None or not password_hash.verify(password, user[1]):
            return render_page(
                request,
                "login.html",
                {"username_value": clean_username, "error": invalid_credentials},
                status_code=401,
            )

        request.session.clear()
        request.session["user_id"] = user[0]
        request.session["username"] = clean_username
        request.session["csrf_token"] = secrets.token_urlsafe(32)
        return RedirectResponse("/ask", status_code=303)

    @application.post("/logout")
    def logout(
        request: Request,
        submitted_csrf_token: str = Form("", alias="csrf_token"),
    ):
        verify_csrf_token(request, submitted_csrf_token)
        request.session.clear()
        return RedirectResponse("/login", status_code=303)

    return application


def initialize_users_database(database_path: Path):
    database_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(database_path)) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY,
                username TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS user_notes (
                user_id INTEGER PRIMARY KEY,
                collection_name TEXT NOT NULL UNIQUE,
                FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
            )
            """
        )
        connection.commit()


def csrf_token_for(request: Request):
    token = request.session.get("csrf_token")
    if not isinstance(token, str):
        token = secrets.token_urlsafe(32)
        request.session["csrf_token"] = token
    return token


def verify_csrf_token(request: Request, submitted_token: str):
    expected_token = request.session.get("csrf_token")
    if not isinstance(expected_token, str) or not secrets.compare_digest(
        expected_token, submitted_token
    ):
        raise HTTPException(status_code=403, detail="Invalid CSRF token.")


def render_page(request: Request, template_name: str, context: dict, status_code=200):
    page_context = {
        "username": request.session.get("username"),
        "csrf_token": csrf_token_for(request),
        **context,
    }
    return templates.TemplateResponse(
        request=request,
        name=template_name,
        context=page_context,
        status_code=status_code,
    )


app = create_app()
