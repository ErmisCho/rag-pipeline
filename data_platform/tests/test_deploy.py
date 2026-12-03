import json
from io import BytesIO
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.parse import parse_qs

import pytest

from fabric import deploy

ENVIRONMENT = f"{deploy.API}/workspaces/workspace/environments/environment"
STAGING = f"{ENVIRONMENT}/staging/libraries"
PUBLISH = f"{ENVIRONMENT}/staging/publish?beta=false"
WHEEL = "gist_platform-0.1.2-py3-none-any.whl"
JAR = "silver-videos-0.1.2.jar"


def environment(state, **details):
    return {"properties": {"publishDetails": {"state": state, **details}}}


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

    def run(*expected, published=None, before_token=()):
        responses = iter([
            *before_token,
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
        ("GET", ENVIRONMENT, environment("Running")),
        ("GET", ENVIRONMENT, environment("Success")),
    ) == 0
    credentials = parse_qs(calls[0][2]["data"].decode())
    assert credentials["client_secret"] == ["secret"]
    assert "client_assertion" not in credentials
    for name, (_, _, kwargs) in zip((WHEEL, JAR), calls[-5:-3], strict=True):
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
        ("GET", ENVIRONMENT, environment("Running")),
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
        ("GET", ENVIRONMENT, environment("Running")),
        ("GET", ENVIRONMENT, environment("Success")),
        published=published,
    ) == 0
    assert "already deployed" not in capsys.readouterr().out


@pytest.mark.parametrize("host", ["wabi-west-europe-redirect.analysis.windows.net", "regional.fabric.microsoft.com"])
def test_accepted_publish_polls_environment(deployment, capsys, host):
    run, calls, sleeps = deployment
    location = f"https://{host}/v1/operations/new-publish?code=private"
    assert run(
        ("GET", ENVIRONMENT, environment("Failed")),
        ("GET", f"{STAGING}?beta=false", {"customLibraries": {"wheelFiles": [WHEEL], "jarFiles": [JAR]}}),
        ("POST", PUBLISH, {}, {"Location": location}),
        ("GET", ENVIRONMENT, environment("Success")),
        ("GET", ENVIRONMENT, environment("Waiting")),
        ("GET", ENVIRONMENT, environment("Success")),
    ) == 0
    assert all(url != location for _, url, _ in calls)
    output = capsys.readouterr().out
    assert output.count(host) == 1
    assert location not in output
    assert "Publish succeeded." in output
    assert sleeps == [30, 30, 30]


def test_publish_waits_for_target_version(deployment):
    run, _, _ = deployment
    assert run(
        ("GET", ENVIRONMENT, environment("Failed")),
        ("GET", f"{STAGING}?beta=false", {"customLibraries": {"wheelFiles": [WHEEL], "jarFiles": [JAR]}}),
        ("POST", PUBLISH, {"publishDetails": {"targetVersion": "new"}},
         {"Location": "https://regional.fabric.microsoft.com/operations/new-publish"}),
        ("GET", ENVIRONMENT, environment("Success", targetVersion="old")),
        ("GET", ENVIRONMENT, environment("Success", targetVersion="new")),
    ) == 0


def test_publish_operation_succeeds_on_first_poll(deployment, monkeypatch, capsys):
    _, calls, sleeps = deployment
    operation = f"{deploy.API}/operations/new%2Fpublish"
    headers = {"Authorization": "Bearer token"}
    deadline = 2 * deploy.POLL_SECONDS

    def fake_request(method, url, **kwargs):
        calls.append((method, url, kwargs))
        if url == operation:
            return {"status": "Succeeded"}, {}
        assert url == ENVIRONMENT
        return environment("Success"), {}

    monkeypatch.setattr(deploy, "request", fake_request)
    deploy.wait_for_publish(ENVIRONMENT, headers, {}, {
        "x-ms-operation-id": "new/publish",
        "Location": "https://regional.fabric.microsoft.com/operations/new-publish?code=private",
    }, deadline)

    assert calls == [("GET", operation, {"headers": headers, "deadline": deadline})]
    assert sleeps == [deploy.POLL_SECONDS]
    assert capsys.readouterr().out.splitlines() == [
        "Fabric publish Location host is regional.fabric.microsoft.com",
        "Publish succeeded.",
    ]


def test_failed_publish_operation_raises_runtime_error(deployment, monkeypatch):
    token = "private-bearer-token"

    def fake_request(method, url, **kwargs):
        assert (method, url) == ("GET", f"{deploy.API}/operations/new-publish")
        return {"status": "Failed", "error": {
            "errorCode": "PublishError",
            "message": f"Rejected Bearer {token}",
        }}, {}

    monkeypatch.setattr(deploy, "request", fake_request)
    with pytest.raises(RuntimeError, match=r"Publish Failed.*PublishError.*Rejected Bearer \[redacted\]") as exc:
        deploy.wait_for_publish(ENVIRONMENT, {"Authorization": f"Bearer {token}"}, {},
                                {"x-ms-operation-id": "new-publish"}, deploy.PUBLISH_TIMEOUT)
    assert token not in str(exc.value)


def test_deploy_uses_oidc_when_client_secret_is_empty(deployment, monkeypatch, capsys):
    run, calls, _ = deployment
    oidc_url = "https://oidc.example/token?api-version=1"
    monkeypatch.setenv("FABRIC_CLIENT_SECRET", "")
    monkeypatch.setenv("ACTIONS_ID_TOKEN_REQUEST_URL", oidc_url)
    monkeypatch.setenv("ACTIONS_ID_TOKEN_REQUEST_TOKEN", "github-request-token")
    libraries = {"customLibraries": {"wheelFiles": [WHEEL], "jarFiles": [JAR]}}
    assert run(
        ("GET", ENVIRONMENT, environment("Success")),
        ("GET", f"{STAGING}?beta=false", libraries),
        ("GET", f"{ENVIRONMENT}/libraries?beta=false", libraries),
        before_token=(("GET", f"{oidc_url}&audience=api://AzureADTokenExchange", {"value": "github-assertion"}),),
    ) == 0
    assert calls[0][2]["headers"] == {"Authorization": "bearer github-request-token"}
    credentials = parse_qs(calls[1][2]["data"].decode(), keep_blank_values=True)
    assert credentials["client_assertion"] == ["github-assertion"]
    assert credentials["client_assertion_type"] == ["urn:ietf:params:oauth:client-assertion-type:jwt-bearer"]
    assert "client_secret" not in credentials
    output = capsys.readouterr()
    assert "github-request-token" not in output.out + output.err
    assert "github-assertion" not in output.out + output.err


@pytest.mark.parametrize(("url", "kwargs", "field", "token"), [
    ("https://oidc.example/token", {"headers": {"Authorization": "bearer private-request-token"}},
     "message", "private-request-token"),
    ("https://login.microsoftonline.com/tenant/oauth2/v2.0/token", {"data": b"client_assertion=private-assertion"},
     "error_description", "private-assertion"),
])
def test_oidc_http_error_redacts_credentials(monkeypatch, url, kwargs, field, token):
    def unauthorized(req, timeout):
        body = json.dumps({field: f"Rejected {token}"}).encode()
        raise HTTPError(url, 401, "Unauthorized", {}, BytesIO(body))

    monkeypatch.setattr(deploy, "urlopen", unauthorized)
    with pytest.raises(RuntimeError, match=r"HTTP 401.*Rejected \[redacted\]") as exc:
        deploy.request("POST" if "data" in kwargs else "GET", url, **kwargs)
    assert token not in str(exc.value)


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
