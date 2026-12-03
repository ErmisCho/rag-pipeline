"""Publish the versioned Gist libraries to a Microsoft Fabric Environment."""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import parse_qs, quote, quote_plus, urlencode
from urllib.request import Request, urlopen

FABRIC_HOST = "https://api.fabric.microsoft.com"
API = f"{FABRIC_HOST}/v1"
POLL_SECONDS = 30
PUBLISH_TIMEOUT = 40 * 60
ACTIVE_STATES = {"Running", "Waiting", "Cancelling"}
FAILED_STATES = {"Failed", "Cancelled"}
MANAGED_LIBRARY = re.compile(r"gist_platform-\d+\.\d+\.\d+-py3-none-any\.whl|silver-videos(?:-\d+\.\d+\.\d+)?\.jar")


def _http_error_details(req, error, headers):
    if not isinstance(error, dict):
        return ""
    aad = req.host == "login.microsoftonline.com"
    fields = ("error", "error_description") if aad else ("errorCode", "message", "moreDetails")
    details = {key: error[key] for key in fields if key in error}
    if not aad and headers:
        request_id = headers.get("x-ms-request-id") or headers.get("RequestId")
        if request_id:
            details["requestId"] = request_id
    if not details:
        return ""

    diagnostic = json.dumps(details)
    credentials = [req.get_header("Authorization", "").removeprefix("Bearer "), os.environ.get("FABRIC_CLIENT_SECRET")]
    if aad and req.data:
        credentials.extend(parse_qs(req.data.decode(errors="replace")).get("client_secret", []))
    for credential in filter(None, credentials):
        for value in (credential, quote(credential, safe=""), quote_plus(credential)):
            diagnostic = diagnostic.replace(json.dumps(value)[1:-1], "[redacted]")
    return f" {diagnostic}"


def request(method, url, *, headers=None, data=None, deadline=None):
    req = Request(url, data=data, headers=headers or {}, method=method)
    for attempt in range(4):
        timeout = 30 if deadline is None else min(30, deadline - time.monotonic())
        if timeout <= 0:
            raise TimeoutError
        try:
            with urlopen(req, timeout=timeout) as response:
                body = response.read()
                return json.loads(body) if body else {}, response.headers
        except HTTPError as exc:
            with exc:
                if exc.code != 429 or attempt == 3:
                    try:
                        error = json.loads(exc.read())
                    except (ValueError, OSError):
                        error = None
                    if (method == "GET" and exc.code == 404 and "/libraries?" in url
                            and isinstance(error, dict) and error.get("errorCode") == "EnvironmentLibrariesNotFound"):
                        return {"libraries": []}, exc.headers
                    details = _http_error_details(req, error, exc.headers)
                    raise RuntimeError(f"{method} failed with HTTP {exc.code}{details}") from None
                delay = int(exc.headers.get("Retry-After", "5"))
            if deadline is not None and time.monotonic() + delay >= deadline:
                raise TimeoutError
            print(f"Rate limited. Retrying in {delay}s.", flush=True)
            time.sleep(delay)


def custom_names(url, headers):
    names = set()
    page_url = url
    while True:
        page, _ = request("GET", page_url, headers=headers)
        if "libraries" in page:
            names.update(item["name"] for item in page["libraries"] if item["libraryType"] == "Custom")
        else:
            grouped = page["customLibraries"] or {}
            for key in ("wheelFiles", "jarFiles", "pyFiles", "tarGzFiles", "rTarFiles"):
                names.update(grouped.get(key) or [])
        token = page.get("continuationToken")
        if not token or token == "null":
            return names
        page_url = f"{url}&{urlencode({'continuationToken': token})}"


def managed_names(names):
    return {name for name in names if MANAGED_LIBRARY.fullmatch(name)}


def wait_for_publish(environment, headers, publish, publish_headers, deadline):
    target = publish.get("publishDetails", {}).get("targetVersion")
    operation = publish_headers.get("Location")
    if operation and not operation.startswith(f"{API}/operations/"):
        raise RuntimeError("Unexpected Fabric publish operation URL")
    next_operation_check = time.monotonic() + int(publish_headers.get("Retry-After", "0"))

    while time.monotonic() < deadline:
        time.sleep(max(0, min(POLL_SECONDS, deadline - time.monotonic())))
        if operation and time.monotonic() >= next_operation_check:
            status, operation_headers = request("GET", operation, headers=headers, deadline=deadline)
            if status["status"] in FAILED_STATES:
                raise RuntimeError(f"Publish {status['status']}")
            if status["status"] == "Succeeded":
                operation = None
            next_operation_check = time.monotonic() + int(operation_headers.get("Retry-After", "30"))

        item, _ = request("GET", environment, headers=headers, deadline=deadline)
        details = item["properties"]["publishDetails"]
        # A previous publish can still be visible while the new operation starts.
        if operation or (target and details.get("targetVersion") != target):
            continue
        state = details["state"]
        if state == "Success":
            print("Publish succeeded.")
            return
        if state in FAILED_STATES:
            raise RuntimeError(f"Publish {state}")

    raise TimeoutError


def deploy(wheel, jar):
    settings = {}
    for key in ("TENANT_ID", "CLIENT_ID", "CLIENT_SECRET", "WORKSPACE_ID", "ENVIRONMENT_ID"):
        name = f"FABRIC_{key}"
        settings[key] = os.environ.get(name)
        if not settings[key]:
            raise RuntimeError(f"Missing {name}")

    new_names = {wheel.name, jar.name}
    if wheel.suffix != ".whl" or jar.suffix != ".jar" or new_names != managed_names(new_names):
        raise RuntimeError("Expected a versioned Gist wheel and a Silver Videos jar")

    tenant = quote(settings["TENANT_ID"], safe="")
    credentials = urlencode({
        "grant_type": "client_credentials",
        "client_id": settings["CLIENT_ID"],
        "client_secret": settings["CLIENT_SECRET"],
        "scope": f"{FABRIC_HOST}/.default",
    }).encode()
    token, _ = request(
        "POST", f"https://login.microsoftonline.com/{tenant}/oauth2/v2.0/token",
        headers={"Content-Type": "application/x-www-form-urlencoded"}, data=credentials,
    )
    headers = {"Authorization": f"Bearer {token['access_token']}"}
    workspace = quote(settings["WORKSPACE_ID"], safe="")
    env_id = quote(settings["ENVIRONMENT_ID"], safe="")
    environment = f"{API}/workspaces/{workspace}/environments/{env_id}"
    staging = f"{environment}/staging/libraries"

    item, _ = request("GET", environment, headers=headers)
    state = item["properties"]["publishDetails"]["state"]
    if state in ACTIVE_STATES:
        raise RuntimeError(f"An environment publish is already active ({state})")

    staged = managed_names(custom_names(f"{staging}?beta=false", headers))
    if (state == "Success" and new_names == staged
            and new_names == managed_names(custom_names(f"{environment}/libraries?beta=false", headers))):
        print("already deployed")
        return

    uploads = {path.name: path.read_bytes() for path in (wheel, jar) if path.name not in staged}
    for name in sorted(staged - new_names):
        print(f"Deleting {name}", flush=True)
        request("DELETE", f"{staging}/{quote(name, safe='')}", headers=headers)

    for name, body in uploads.items():
        print(f"Uploading {name}", flush=True)
        request(
            "POST", f"{staging}/{quote(name, safe='')}", data=body,
            headers={**headers, "Content-Type": "application/octet-stream"},
        )

    print("Publishing Fabric Environment.", flush=True)
    deadline = time.monotonic() + PUBLISH_TIMEOUT
    publish, publish_headers = request(
        "POST", f"{environment}/staging/publish?beta=false", headers=headers, deadline=deadline,
    )
    wait_for_publish(environment, headers, publish, publish_headers, deadline)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("jar", type=Path)
    args = parser.parse_args(argv)
    try:
        deploy(args.wheel, args.jar)
    except TimeoutError:
        print("Fabric request or publish timed out.", file=sys.stderr)
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        print("Could not read the artifacts or a Fabric API response.", file=sys.stderr)
    else:
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
