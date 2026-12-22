from fastapi.testclient import TestClient

from pathwarrant.pipeline import Result
from pathwarrant.server import app


class FakeEngine:
    def ask(self, question, passages):
        return Result(False, 0.2, 0.5, "x", passages[0].idx, [], [], [0.1])


def test_api_validates_and_returns_decision():
    app.state.engine = FakeEngine()
    with TestClient(app) as client:
        good = {"question": "Who?", "passages": [{"idx": 7, "title": "T", "text": "Body."}]}
        reply = client.post("/api/ask", json=good)
        assert reply.status_code == 200
        assert reply.json()["answered"] is False and reply.json()["source"] == 7
        assert client.post("/api/ask", json={"question": "Who?", "passages": []}).status_code == 422
