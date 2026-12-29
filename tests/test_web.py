import re
import sqlite3

import httpx2
from fastapi.testclient import TestClient
from pwdlib import PasswordHash
from pwdlib.hashers.argon2 import Argon2Hasher

import app as web_app


class FakeCollection:
    def __init__(self, paragraph="A fact from notes."):
        self.paragraph = paragraph
        self.queries = []

    def count(self):
        return 2

    def query(self, **kwargs):
        self.queries.append(kwargs)
        return {
            "documents": [[self.paragraph, "A distant paragraph."]],
            "distances": [[0.25, 1.5]],
        }


class FakeGemini:
    def __init__(self, output_text="A grounded answer."):
        self.interactions = self
        self.calls = []
        self.output_text = output_text

    def create(self, **kwargs):
        self.calls.append(kwargs)

        class Response:
            pass

        response = Response()
        response.output_text = self.output_text
        return response


class FailingGemini(FakeGemini):
    def create(self, **kwargs):
        raise httpx2.HTTPError("private transport details")


def get_csrf_token(client, path):
    response = client.get(path)
    assert response.status_code == 200
    return re.search(
        r'name="csrf_token" value="([^"]+)"', response.text
    ).group(1)


def create_test_app(monkeypatch, tmp_path, collection=None, gemini=None):
    monkeypatch.setattr(
        web_app,
        "build_collection",
        lambda *_: collection or FakeCollection(),
    )
    return web_app.create_app(
        notes_path=tmp_path / "notes.txt",
        database_path=tmp_path / "chroma_db",
        users_database_path=tmp_path / "users.db",
        secret_key="test-secret-key",
        gemini_client=gemini or FakeGemini(),
    )


def signup_and_login(client, username="alice"):
    signup_token = get_csrf_token(client, "/signup")
    client.post(
        "/signup",
        data={
            "username": username,
            "password": "correct horse",
            "csrf_token": signup_token,
        },
    )
    login_token = get_csrf_token(client, "/login")
    response = client.post(
        "/login",
        data={
            "username": username,
            "password": "correct horse",
            "csrf_token": login_token,
        },
    )
    assert response.status_code == 200


def test_question_page_indexes_once_and_shows_answer_and_matches(monkeypatch, tmp_path):
    collection = FakeCollection()
    gemini = FakeGemini()
    builds = []

    def build_collection(notes_path, database_path):
        builds.append((notes_path, database_path))
        return collection

    monkeypatch.setattr(web_app, "build_collection", build_collection)
    client_app = web_app.create_app(
        notes_path=tmp_path / "notes.txt",
        database_path=tmp_path / "chroma_db",
        users_database_path=tmp_path / "users.db",
        secret_key="test-secret-key",
        gemini_client=gemini,
    )

    with TestClient(client_app) as client:
        assert client.get("/").status_code == 200
        signup_and_login(client)
        token = get_csrf_token(client, "/ask")
        response = client.post(
            "/ask",
            data={"question": "What is in my notes?", "csrf_token": token},
        )

    assert response.status_code == 200
    assert len(builds) == 1
    assert "A grounded answer." in response.text
    assert "A fact from notes." in response.text
    assert "0.2500" in response.text
    assert "A distant paragraph." not in response.text
    assert len(gemini.calls) == 1


def test_question_page_rejects_empty_and_overlong_questions(monkeypatch, tmp_path):
    collection = FakeCollection()
    gemini = FakeGemini()
    client_app = create_test_app(
        monkeypatch, tmp_path, collection=collection, gemini=gemini
    )

    with TestClient(client_app) as client:
        signup_and_login(client)
        token = get_csrf_token(client, "/ask")
        empty_response = client.post(
            "/ask", data={"question": "   ", "csrf_token": token}
        )
        long_response = client.post(
            "/ask", data={"question": "x" * 501, "csrf_token": token}
        )

    assert empty_response.status_code == 400
    assert "Please enter a question." in empty_response.text
    assert long_response.status_code == 400
    assert "500 characters or fewer" in long_response.text
    assert not collection.queries
    assert not gemini.calls


def test_signup_stores_argon2_hash_and_rejects_duplicate_username(
    monkeypatch, tmp_path
):
    client_app = create_test_app(monkeypatch, tmp_path)
    with TestClient(client_app) as client:
        token = get_csrf_token(client, "/signup")
        created = client.post(
            "/signup",
            data={
                "username": "alice",
                "password": "correct horse",
                "csrf_token": token,
            },
            follow_redirects=False,
        )
        duplicate = client.post(
            "/signup",
            data={
                "username": "alice",
                "password": "another pass",
                "csrf_token": token,
            },
        )

    assert created.status_code == 303
    assert created.headers["location"] == "/login"
    assert duplicate.status_code == 409
    assert "already taken" in duplicate.text
    with sqlite3.connect(tmp_path / "users.db") as connection:
        password_digest = connection.execute(
            "SELECT password_hash FROM users WHERE username = ?", ("alice",)
        ).fetchone()[0]
    hasher = PasswordHash((Argon2Hasher(),))
    assert password_digest.startswith("$argon2id$")
    assert hasher.verify("correct horse", password_digest)


def test_signup_rejects_short_password(monkeypatch, tmp_path):
    client_app = create_test_app(monkeypatch, tmp_path)
    with TestClient(client_app) as client:
        token = get_csrf_token(client, "/signup")
        response = client.post(
            "/signup",
            data={"username": "alice", "password": "short", "csrf_token": token},
        )

    assert response.status_code == 400
    assert "at least 8 characters" in response.text


def test_login_uses_same_message_for_unknown_user_and_wrong_password(
    monkeypatch, tmp_path
):
    client_app = create_test_app(monkeypatch, tmp_path)
    with TestClient(client_app) as client:
        signup_token = get_csrf_token(client, "/signup")
        client.post(
            "/signup",
            data={
                "username": "alice",
                "password": "correct horse",
                "csrf_token": signup_token,
            },
        )
        login_token = get_csrf_token(client, "/login")
        unknown = client.post(
            "/login",
            data={
                "username": "unknown",
                "password": "correct horse",
                "csrf_token": login_token,
            },
        )
        wrong_password = client.post(
            "/login",
            data={
                "username": "alice",
                "password": "incorrect",
                "csrf_token": login_token,
            },
        )

    message = "Invalid username or password."
    assert unknown.status_code == 401
    assert wrong_password.status_code == 401
    assert message in unknown.text
    assert message in wrong_password.text


def test_login_rotates_csrf_and_logout_clears_session(monkeypatch, tmp_path):
    client_app = create_test_app(monkeypatch, tmp_path)
    with TestClient(client_app) as client:
        signup_token = get_csrf_token(client, "/signup")
        client.post(
            "/signup",
            data={
                "username": "alice",
                "password": "correct horse",
                "csrf_token": signup_token,
            },
        )
        login_token = get_csrf_token(client, "/login")
        login_response = client.post(
            "/login",
            data={
                "username": "alice",
                "password": "correct horse",
                "csrf_token": login_token,
            },
            follow_redirects=False,
        )
        ask_token = get_csrf_token(client, "/ask")
        page = client.post(
            "/ask",
            data={"question": "What is in my notes?", "csrf_token": ask_token},
        )
        logout_response = client.post(
            "/logout",
            data={"csrf_token": ask_token},
            follow_redirects=False,
        )
        token_after_logout = get_csrf_token(client, "/ask")
        unauthenticated = client.post(
            "/ask",
            data={"question": "No access", "csrf_token": token_after_logout},
            follow_redirects=False,
        )

    assert "samesite=lax" in login_response.headers.get("set-cookie", "").lower()
    assert login_response.status_code == 303
    assert ask_token != login_token
    assert "Signed in as alice" in page.text
    assert "A grounded answer." in page.text
    assert logout_response.status_code == 303
    assert logout_response.headers["location"] == "/login"
    assert token_after_logout != ask_token
    assert unauthenticated.status_code == 303
    assert unauthenticated.headers["location"] == "/login"


def test_all_post_routes_reject_missing_csrf_token(monkeypatch, tmp_path):
    client_app = create_test_app(monkeypatch, tmp_path)
    with TestClient(client_app) as client:
        responses = [
            client.post(
                "/signup", data={"username": "alice", "password": "correct horse"}
            ),
            client.post(
                "/login", data={"username": "alice", "password": "correct horse"}
            ),
            client.post("/logout"),
            client.post("/ask", data={"question": "hello"}),
        ]

    assert [response.status_code for response in responses] == [403, 403, 403, 403]


def test_question_page_escapes_model_and_note_output(monkeypatch, tmp_path):
    collection = FakeCollection("<script>notes()</script>")
    gemini = FakeGemini("<script>answer()</script>")
    client_app = create_test_app(
        monkeypatch, tmp_path, collection=collection, gemini=gemini
    )
    with TestClient(client_app) as client:
        signup_and_login(client)
        ask_token = get_csrf_token(client, "/ask")
        response = client.post(
            "/ask",
            data={"question": "What is in my notes?", "csrf_token": ask_token},
        )

    assert "&lt;script&gt;answer()&lt;/script&gt;" in response.text
    assert "&lt;script&gt;notes()&lt;/script&gt;" in response.text
    assert "<script>answer()</script>" not in response.text
    assert "<script>notes()</script>" not in response.text


def test_gemini_failure_returns_short_user_facing_error(monkeypatch, tmp_path):
    client_app = create_test_app(monkeypatch, tmp_path, gemini=FailingGemini())
    with TestClient(client_app) as client:
        signup_and_login(client)
        ask_token = get_csrf_token(client, "/ask")
        response = client.post(
            "/ask",
            data={"question": "What is in my notes?", "csrf_token": ask_token},
        )

    assert response.status_code == 503
    assert "The answer service is unavailable. Please try again." in response.text
    assert "private transport details" not in response.text
