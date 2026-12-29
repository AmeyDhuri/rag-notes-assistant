import asyncio
import re
import sqlite3

import httpx2
import pytest
from fastapi.testclient import TestClient
from pwdlib import PasswordHash
from pwdlib.hashers.argon2 import Argon2Hasher

import app as web_app


class FakeCollection:
    def __init__(self):
        self.documents = []
        self.queries = []

    def add(self, documents, ids):
        if len(documents) != len(ids):
            raise ValueError("documents and IDs must match")
        self.documents = list(documents)

    def count(self):
        return len(self.documents)

    def query(self, **kwargs):
        self.queries.append(kwargs)
        limit = kwargs["n_results"]
        selected = self.documents[:limit]
        return {
            "documents": [selected],
            "distances": [[0.25] * len(selected)],
        }


class FakeVectorClient:
    def __init__(self):
        self.collections = {}
        self.fail_next_add = False

    def create_collection(self, name):
        collection = FakeCollection()
        if self.fail_next_add:
            self.fail_next_add = False

            def fail_add(documents, ids):
                raise RuntimeError("indexing failed")

            collection.add = fail_add
        self.collections[name] = collection
        return collection

    def get_collection(self, name):
        return self.collections[name]

    def delete_collection(self, name):
        del self.collections[name]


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


def create_test_app(
    tmp_path,
    vector_client=None,
    gemini=None,
    users_database_path=None,
):
    return web_app.create_app(
        database_path=tmp_path / "chroma",
        users_database_path=users_database_path or tmp_path / "users.db",
        secret_key="test-secret-key",
        vector_client=vector_client or FakeVectorClient(),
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
    login_existing(client, username)


def login_existing(client, username="alice"):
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


def upload_notes(client, content=b"A fact from notes.", filename="notes.txt"):
    token = get_csrf_token(client, "/ask")
    return client.post(
        "/notes/upload",
        data={"csrf_token": token},
        files={"file": (filename, content, "text/plain")},
        follow_redirects=False,
    )


def ask_question(client, question="What is in my notes?"):
    token = get_csrf_token(client, "/ask")
    return client.post(
        "/ask",
        data={"question": question, "csrf_token": token},
    )


def active_name(database_path, user_id=1):
    with sqlite3.connect(database_path) as connection:
        row = connection.execute(
            "SELECT collection_name FROM user_notes WHERE user_id = ?", (user_id,)
        ).fetchone()
    return row[0] if row else None


def test_ask_uses_uploaded_user_notes_and_shows_upload_controls(tmp_path):
    vector_client = FakeVectorClient()
    gemini = FakeGemini()
    client_app = create_test_app(tmp_path, vector_client, gemini)

    with TestClient(client_app) as client:
        signup_and_login(client)
        page = client.get("/ask")
        assert "Upload your notes" in page.text
        assert "Do not upload private or sensitive data." in page.text
        upload_response = upload_notes(client)
        response = ask_question(client)

    assert upload_response.status_code == 303
    assert response.status_code == 200
    assert "A grounded answer." in response.text
    assert "A fact from notes." in response.text
    assert "0.2500" in response.text
    assert "Delete my notes" in response.text
    assert gemini.calls[0]["input"].find("A fact from notes.") >= 0


def test_two_users_cannot_see_each_others_notes(tmp_path):
    vector_client = FakeVectorClient()
    gemini = FakeGemini()
    client_app = create_test_app(tmp_path, vector_client, gemini)

    with TestClient(client_app) as alice:
        signup_and_login(alice, "alice")
        assert upload_notes(alice, b"ALICE PRIVATE NOTES").status_code == 303
        alice_response = ask_question(alice)

    with TestClient(client_app) as bob:
        signup_and_login(bob, "bob")
        assert upload_notes(bob, b"BOB PRIVATE NOTES").status_code == 303
        bob_response = ask_question(bob)

    assert "ALICE PRIVATE NOTES" in alice_response.text
    assert "BOB PRIVATE NOTES" not in alice_response.text
    assert "BOB PRIVATE NOTES" in bob_response.text
    assert "ALICE PRIVATE NOTES" not in bob_response.text
    assert "ALICE PRIVATE NOTES" in gemini.calls[0]["input"]
    assert "BOB PRIVATE NOTES" not in gemini.calls[0]["input"]
    assert "BOB PRIVATE NOTES" in gemini.calls[1]["input"]
    assert "ALICE PRIVATE NOTES" not in gemini.calls[1]["input"]


def test_question_without_notes_prompts_for_upload_without_gemini(tmp_path):
    gemini = FakeGemini()
    client_app = create_test_app(tmp_path, gemini=gemini)
    with TestClient(client_app) as client:
        signup_and_login(client)
        response = ask_question(client)

    assert response.status_code == 400
    assert "Upload a notes file before asking" in response.text
    assert "Upload notes" in response.text
    assert not gemini.calls


@pytest.mark.parametrize(
    ("filename", "content", "message"),
    [
        ("notes.pdf", b"valid text", "Choose a .txt file."),
        ("notes.txt", b"", "The notes file is empty."),
        ("notes.txt", b"\xff\xfe", "valid UTF-8"),
        ("notes.txt", b" \n\t ", "The notes file is empty."),
    ],
)
def test_upload_validates_type_encoding_and_empty_content(
    tmp_path, filename, content, message
):
    client_app = create_test_app(tmp_path)
    with TestClient(client_app) as client:
        signup_and_login(client)
        response = upload_notes(client, content, filename)

    assert response.status_code == 400
    assert message in response.text


def test_upload_rejects_file_over_1_mib_and_keeps_old_notes(tmp_path):
    vector_client = FakeVectorClient()
    client_app = create_test_app(tmp_path, vector_client)
    with TestClient(client_app) as client:
        signup_and_login(client)
        assert upload_notes(client, b"Previously indexed notes.").status_code == 303
        previous_collection = active_name(tmp_path / "users.db")
        response = upload_notes(client, b"x" * (web_app.MAX_UPLOAD_BYTES + 1))

    assert response.status_code == 413
    assert "1 MiB or smaller" in response.text
    assert active_name(tmp_path / "users.db") == previous_collection
    assert vector_client.collections[previous_collection].documents == [
        "Previously indexed notes."
    ]


def test_upload_accepts_a_file_at_the_1_mib_limit(tmp_path):
    vector_client = FakeVectorClient()
    client_app = create_test_app(tmp_path, vector_client)
    with TestClient(client_app) as client:
        signup_and_login(client)
        response = upload_notes(client, b"x" * web_app.MAX_UPLOAD_BYTES)

    assert response.status_code == 303
    collection_name = active_name(tmp_path / "users.db")
    chunks = vector_client.collections[collection_name].documents
    assert len(chunks) <= web_app.MAX_CHUNKS
    assert all(len(chunk) <= web_app.MAX_CHUNK_CHARS for chunk in chunks)


def test_new_upload_replaces_the_users_previous_notes(tmp_path):
    vector_client = FakeVectorClient()
    client_app = create_test_app(tmp_path, vector_client)
    with TestClient(client_app) as client:
        signup_and_login(client)
        assert upload_notes(client, b"Old note.").status_code == 303
        old_collection = active_name(tmp_path / "users.db")
        assert upload_notes(client, b"Replacement note.").status_code == 303
        new_collection = active_name(tmp_path / "users.db")
        response = ask_question(client)

    assert new_collection != old_collection
    assert old_collection not in vector_client.collections
    assert list(vector_client.collections) == [new_collection]
    assert "Replacement note." in response.text
    assert "Old note." not in response.text


def test_oversized_request_body_is_rejected_before_multipart_parsing(tmp_path):
    client_app = create_test_app(tmp_path)
    body = b"x" * (web_app.MAX_UPLOAD_REQUEST_BYTES + 1)
    with TestClient(client_app) as client:
        response = client.post(
            "/notes/upload",
            content=body,
            headers={"content-type": "multipart/form-data; boundary=invalid"},
        )

    assert response.status_code == 413
    assert "Upload request is too large." in response.text


def test_body_limit_counts_streamed_bytes_when_content_length_is_missing():
    max_bytes = 16
    messages = iter(
        [
            {"type": "http.request", "body": b"x" * 10, "more_body": True},
            {"type": "http.request", "body": b"y" * 7, "more_body": True},
        ]
    )
    application_called = False
    sent = []

    async def receive():
        return next(messages)

    async def send(message):
        sent.append(message)

    async def inner_app(scope, receive, send):
        nonlocal application_called
        application_called = True

    middleware = web_app.UploadRequestSizeLimitMiddleware(inner_app, max_bytes)
    scope = {"type": "http", "method": "POST", "path": "/notes/upload", "headers": []}
    asyncio.run(middleware(scope, receive, send))

    assert not application_called
    assert sent[0]["status"] == 413


def test_upload_without_login_redirects(tmp_path):
    client_app = create_test_app(tmp_path)
    with TestClient(client_app) as client:
        response = upload_notes(client)

    assert response.status_code == 303
    assert response.headers["location"] == "/login"


def test_chunking_respects_length_and_rejects_too_many_chunks():
    chunks = web_app.chunk_notes(("A sentence. " * 120).strip())
    assert chunks
    assert all(len(chunk) <= 800 for chunk in chunks)

    excessive_text = "\n\n".join("x" for _ in range(web_app.MAX_CHUNKS + 1))
    with pytest.raises(web_app.UploadValidationError, match="1,500-chunk limit"):
        web_app.chunk_notes(excessive_text)


def test_failed_replacement_preserves_existing_notes(tmp_path):
    vector_client = FakeVectorClient()
    client_app = create_test_app(tmp_path, vector_client)
    with TestClient(client_app) as client:
        signup_and_login(client)
        assert upload_notes(client, b"Stable notes.").status_code == 303
        previous_collection = active_name(tmp_path / "users.db")
        vector_client.fail_next_add = True
        failed = upload_notes(client, b"Replacement notes.")
        ask_response = ask_question(client)

    assert failed.status_code == 503
    assert "Your previous notes are unchanged." in failed.text
    assert active_name(tmp_path / "users.db") == previous_collection
    assert previous_collection in vector_client.collections
    assert len(vector_client.collections) == 1
    assert "Stable notes." in ask_response.text
    assert "Replacement notes." not in ask_response.text


def test_notes_survive_app_restart(tmp_path):
    vector_client = FakeVectorClient()
    database_path = tmp_path / "users.db"
    first_app = create_test_app(
        tmp_path, vector_client, users_database_path=database_path
    )
    with TestClient(first_app) as client:
        signup_and_login(client)
        assert upload_notes(client, b"Persistent notes after restart.").status_code == 303
        collection_name = active_name(database_path)

    restarted_app = create_test_app(
        tmp_path, vector_client, users_database_path=database_path
    )
    with TestClient(restarted_app) as client:
        login_token = get_csrf_token(client, "/login")
        client.post(
            "/login",
            data={
                "username": "alice",
                "password": "correct horse",
                "csrf_token": login_token,
            },
        )
        response = ask_question(client)

    assert active_name(database_path) == collection_name
    assert collection_name in vector_client.collections
    assert "Persistent notes after restart." in response.text


def test_delete_notes_removes_only_current_users_collection(tmp_path):
    vector_client = FakeVectorClient()
    client_app = create_test_app(tmp_path, vector_client)
    with TestClient(client_app) as alice:
        signup_and_login(alice, "alice")
        upload_notes(alice, b"Alice notes.")
        alice_collection = active_name(tmp_path / "users.db", 1)

    with TestClient(client_app) as bob:
        signup_and_login(bob, "bob")
        upload_notes(bob, b"Bob notes.")
        bob_collection = active_name(tmp_path / "users.db", 2)

    with TestClient(client_app) as alice:
        login_existing(alice, "alice")
        token = get_csrf_token(alice, "/ask")
        response = alice.post("/notes/delete", data={"csrf_token": token})

    assert response.status_code == 200
    assert active_name(tmp_path / "users.db", 1) is None
    assert active_name(tmp_path / "users.db", 2) == bob_collection
    assert alice_collection not in vector_client.collections
    assert bob_collection in vector_client.collections


def test_signup_stores_argon2_hash_and_rejects_duplicate_username(tmp_path):
    client_app = create_test_app(tmp_path)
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
    with sqlite3.connect(tmp_path / "users.db") as connection:
        password_digest = connection.execute(
            "SELECT password_hash FROM users WHERE username = ?", ("alice",)
        ).fetchone()[0]
    hasher = PasswordHash((Argon2Hasher(),))
    assert password_digest.startswith("$argon2id$")
    assert hasher.verify("correct horse", password_digest)


def test_signup_rejects_short_password(tmp_path):
    client_app = create_test_app(tmp_path)
    with TestClient(client_app) as client:
        token = get_csrf_token(client, "/signup")
        response = client.post(
            "/signup",
            data={"username": "alice", "password": "short", "csrf_token": token},
        )

    assert response.status_code == 400
    assert "at least 8 characters" in response.text


def test_login_uses_same_message_for_unknown_user_and_wrong_password(tmp_path):
    client_app = create_test_app(tmp_path)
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


def test_login_rotates_csrf_and_logout_clears_session(tmp_path):
    client_app = create_test_app(tmp_path)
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
        upload_notes(client)
        page = ask_question(client)
        logout_response = client.post(
            "/logout",
            data={"csrf_token": get_csrf_token(client, "/ask")},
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


def test_all_authenticated_post_routes_reject_missing_csrf_token(tmp_path):
    client_app = create_test_app(tmp_path)
    with TestClient(client_app) as client:
        signup_and_login(client)
        responses = [
            client.post(
                "/signup", data={"username": "alice", "password": "correct horse"}
            ),
            client.post(
                "/login", data={"username": "alice", "password": "correct horse"}
            ),
            client.post("/logout"),
            client.post("/ask", data={"question": "hello"}),
            client.post(
                "/notes/upload",
                data={"csrf_token": ""},
                files={"file": ("notes.txt", b"hello", "text/plain")},
            ),
            client.post("/notes/delete"),
        ]

    assert [response.status_code for response in responses] == [
        403,
        403,
        403,
        403,
        403,
        403,
    ]


def test_question_page_escapes_model_and_uploaded_notes(tmp_path):
    vector_client = FakeVectorClient()
    gemini = FakeGemini("<script>answer()</script>")
    client_app = create_test_app(tmp_path, vector_client, gemini)
    with TestClient(client_app) as client:
        signup_and_login(client)
        upload_notes(client, b"<script>notes()</script>")
        response = ask_question(client)

    assert "&lt;script&gt;answer()&lt;/script&gt;" in response.text
    assert "&lt;script&gt;notes()&lt;/script&gt;" in response.text
    assert "<script>answer()</script>" not in response.text
    assert "<script>notes()</script>" not in response.text


def test_gemini_failure_returns_short_user_facing_error(tmp_path):
    client_app = create_test_app(tmp_path, gemini=FailingGemini())
    with TestClient(client_app) as client:
        signup_and_login(client)
        upload_notes(client)
        response = ask_question(client)

    assert response.status_code == 503
    assert "The answer service is unavailable. Please try again." in response.text
    assert "private transport details" not in response.text
