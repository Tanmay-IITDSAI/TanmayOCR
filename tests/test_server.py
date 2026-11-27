import importlib
import sys

from fastapi.testclient import TestClient

from common import ROOT


def test_external_front_end_gets_cors_and_no_browser_prompt(tmp_path, monkeypatch):
    monkeypatch.setenv("EHAR_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("EHAR_PASSWORD", "pw")
    monkeypatch.setenv("EHAR_ALLOWED_ORIGINS", "https://ehar.netlify.app/")
    sys.path.insert(0, str(ROOT / "webapp"))
    server = importlib.reload(importlib.import_module("server"))
    client = TestClient(server.app)  # no lifespan: the worker is not started
    origin = {"Origin": "https://ehar.netlify.app"}

    preflight = client.options("/api/upload", headers={
        **origin, "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "authorization,x-ehar-client"})
    assert preflight.status_code == 200
    assert preflight.headers["access-control-allow-origin"] == origin["Origin"]

    denied = client.get("/api/about", headers={**origin, "X-EHAR-Client": "1"})
    assert denied.status_code == 401 and "www-authenticate" not in denied.headers
    assert denied.headers["access-control-allow-origin"] == origin["Origin"]
    assert "www-authenticate" in client.get("/api/about").headers

    allowed = client.get("/api/about", headers={**origin, "Authorization": "Basic dTpwdw=="})
    assert allowed.json()["author"] == "Tanmay Kumar Shrivastava"
    other = client.get("/api/about", headers={"Origin": "https://evil.example", "Authorization": "Basic dTpwdw=="})
    assert "access-control-allow-origin" not in other.headers
