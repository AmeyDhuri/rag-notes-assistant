import os
import secrets
import sqlite3
from contextlib import asynccontextmanager, closing
from pathlib import Path

import httpx2
from dotenv import load_dotenv
from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from google import genai
from google.genai import errors
from pwdlib import PasswordHash
from pwdlib.hashers.argon2 import Argon2Hasher
from starlette.middleware.sessions import SessionMiddleware

from rag import build_collection, generate_answer, retrieve_matches


BASE_DIR = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))
password_hash = PasswordHash((Argon2Hasher(),))


def create_app(
    *,
    notes_path=BASE_DIR / "notes.txt",
    database_path=BASE_DIR / "chroma_db",
    users_database_path=BASE_DIR / "users.db",
    secret_key=None,
    collection=None,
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
        if application.state.collection is None:
            application.state.collection = build_collection(
                Path(notes_path), Path(database_path)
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
    application.state.collection = collection
    application.state.gemini_client = gemini_client
    application.state.users_database_path = Path(users_database_path)

    @application.get("/", response_class=HTMLResponse)
    @application.get("/ask", response_class=HTMLResponse)
    def question_page(request: Request):
        return render_page(
            request,
            "ask.html",
            {"question": "", "matches": [], "answer": None, "error": None},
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
                },
                status_code=400,
            )

        matches = retrieve_matches(cleaned_question, request.app.state.collection)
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
