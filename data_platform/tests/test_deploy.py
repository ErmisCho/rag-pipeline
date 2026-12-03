import json
from io import BytesIO
from types import SimpleNamespace
from urllib.error import HTTPError

import pytest

from fabric import deploy

ENVIRONMENT = f"{deploy.API}/workspaces/workspace/environments/environment"
STAGING = f"{ENVIRONMENT}/staging/libraries"
PUBLISH = f"{ENVIRONMENT}/staging/publish?beta=false"
WHEEL = "gist_platform-0.1.2-py3-none-any.whl"
JAR = "silver-videos-0.1.2.jar"


def environment(state):
    return {"properties": {"publishDetails": {"state": state}}}


@pytest.fixture
def deployment(monkeypatch):
    for key, value in {
        "TENANT_ID": "tenant", "CLIENT_ID": "client", "CLIENT_SECRET": "secret",
        "WORKSPACE_ID": "workspace", "ENVIRONMENT_ID": "environment",
    }.items():
        monkeypatch.setenv(f"FABRIC_{key}", value)
    monkeypatch.setattr(deploy.Path, "read_bytes", lambda path: path.name.encode())
    calls = []
    sleeps = []
    monkeypatch.setattr(deploy, "time", SimpleNamespace(monotonic=lambda: sum(sleeps), sleep=sleeps.append))

    def run(*expected, published=None):
        responses = iter([
            ("POST", "https://login.microsoftonline.com/tenant/oauth2/v2.0/token", {"access_token": "token"}),
            *expected,
        ])

        def fake_request(method, url, **kwargs):
            calls.append((method, url, kwargs))
            if published is not None and (method, url) == ("GET", f"{ENVIRONMENT}/libraries?beta=false"):
                return published, {}
            expected_method, expected_url, body, *headers = next(responses)
            assert (method, url) == (expected_method, expected_url)
            return body, headers[0] if headers else {}

        monkeypatch.setattr(deploy, "request", fake_request)
        result = deploy.main([WHEEL, JAR])
        assert next(responses, None) is None
        return result

    return run, calls, sleeps


def test_deletes_only_old_managed_custom_libraries(deployment):
    run, calls, _ = deployment
    old_wheel = "gist_platform-0.1.1-py3-none-any.whl"
    libraries = [
        {"libraryType": "Custom", "name": name}
        for name in (old_wheel, "silver-videos.jar", "silver-videos-udfs.jar", "unrelated.whl",
                     "gist_platform-tools.py", "other.jar")
    ]
    libraries.append({"libraryType": "External", "name": "gist_platform-external.whl"})
    assert run(
        ("GET", ENVIRONMENT, environment("Success")),
        ("GET", f"{STAGING}?beta=false", {"libraries": libraries, "continuationToken": "a+b"}),
        ("GET", f"{STAGING}?beta=false&continuationToken=a%2Bb", {"libraries": []}),
        ("DELETE", f"{STAGING}/{old_wheel}", {}),
        ("DELETE", f"{STAGING}/silver-videos.jar", {}),
        ("POST", f"{STAGING}/{WHEEL}", {}),
        ("POST", f"{STAGING}/{JAR}", {}),
        ("POST", PUBLISH, {}),
        ("GET", ENVIRONMENT, environment("Success")),
    ) == 0
    for name, (_, _, kwargs) in zip((WHEEL, JAR), calls[-4:-2], strict=True):
        assert kwargs["data"] == name.encode()
        assert kwargs["headers"]["Content-Type"] == "application/octet-stream"


@pytest.mark.parametrize("state", ["Failed", "Cancelled"])
def test_unsuccessful_publish_exits_nonzero(deployment, capsys, state):
    run, _, _ = deployment
    assert run(
        ("GET", ENVIRONMENT, environment("Success")),
        ("GET", f"{STAGING}?beta=false", {"customLibraries": {"wheelFiles": [WHEEL], "jarFiles": [JAR]}}),
        ("GET", f"{ENVIRONMENT}/libraries?beta=false", {"libraries": []}),
        ("POST", PUBLISH, {}),
        ("GET", ENVIRONMENT, environment(state)),
    ) == 1
    assert f"Publish {state}" in capsys.readouterr().err


@pytest.mark.parametrize("state", ["Running", "Waiting", "Cancelling"])
def test_active_publish_blocks_deploy(deployment, state):
    run, _, _ = deployment
    assert run(("GET", ENVIRONMENT, environment(state))) == 1


def test_already_deployed_requires_published_libraries(deployment, capsys):
    run, _, _ = deployment
    libraries = {"libraries": [{"libraryType": "Custom", "name": name} for name in (WHEEL, JAR)]}
    assert run(
        ("GET", ENVIRONMENT, environment("Success")),
        ("GET", f"{STAGING}?beta=false", libraries),
        ("GET", f"{ENVIRONMENT}/libraries?beta=false", libraries),
    ) == 0
    assert capsys.readouterr().out.strip() == "already deployed"


def test_republishes_to_remove_legacy_jar(deployment, capsys):
    run, _, _ = deployment
    staged = {"customLibraries": {"wheelFiles": [WHEEL], "jarFiles": [JAR, "silver-videos.jar"]}}
    published = {"customLibraries": {"wheelFiles": [WHEEL], "jarFiles": [JAR]}}
    assert run(
        ("GET", ENVIRONMENT, environment("Success")),
        ("GET", f"{STAGING}?beta=false", staged),
        ("DELETE", f"{STAGING}/silver-videos.jar", {}),
        ("POST", PUBLISH, {}),
        ("GET", ENVIRONMENT, environment("Success")),
        published=published,
    ) == 0
    assert "already deployed" not in capsys.readouterr().out


def test_accepted_publish_waits_for_operation(deployment):
    run, _, sleeps = deployment
    location = f"{deploy.API}/operations/new-publish"
    assert run(
        ("GET", ENVIRONMENT, environment("Failed")),
        ("GET", f"{STAGING}?beta=false", {"customLibraries": {"wheelFiles": [WHEEL], "jarFiles": [JAR]}}),
        ("POST", PUBLISH, {}, {"Location": location, "Retry-After": "60"}),
        ("GET", ENVIRONMENT, environment("Success")),
        ("GET", location, {"status": "Running"}),
        ("GET", ENVIRONMENT, environment("Running")),
        ("GET", location, {"status": "Succeeded"}),
        ("GET", ENVIRONMENT, environment("Success")),
    ) == 0
    assert sleeps == [30, 30, 30]


def test_rate_limit_uses_retry_after_and_stops(monkeypatch):
    delays = []

    def rate_limited(req, timeout):
        raise HTTPError(req.full_url, 429, "Too Many Requests", {"Retry-After": "7"}, BytesIO())

    monkeypatch.setattr(deploy, "urlopen", rate_limited)
    monkeypatch.setattr(deploy, "time", SimpleNamespace(sleep=delays.append))
    with pytest.raises(RuntimeError, match="HTTP 429"):
        deploy.request("GET", ENVIRONMENT)
    assert delays == [7, 7, 7]


def test_fabric_http_error_reports_details_without_bearer_token(monkeypatch):
    token = "private-bearer-token"
    url = f"{STAGING}/{JAR}"

    def unauthorized(req, timeout):
        assert req.get_header("Authorization") == f"Bearer {token}"
        body = json.dumps({
            "errorCode": "Unauthorized",
            "message": "Caller cannot delete this library",
            "moreDetails": [{"message": f"Rejected Bearer {token}"}],
        }).encode()
        raise HTTPError(url, 401, "Unauthorized", {"x-ms-request-id": "fabric-request-id"}, BytesIO(body))

    monkeypatch.setattr(deploy, "urlopen", unauthorized)
    with pytest.raises(RuntimeError, match="DELETE failed with HTTP 401") as exc:
        deploy.request("DELETE", url, headers={"Authorization": f"Bearer {token}"})
    message = str(exc.value)
    assert '"errorCode": "Unauthorized"' in message
    assert "Caller cannot delete this library" in message
    assert "moreDetails" in message
    assert "fabric-request-id" in message
    assert token not in message
