"""Shared transport for an OpenAI-compatible chat-completions endpoint."""

import json
import os
from pathlib import Path
import re
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener

CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"


class ModelError(RuntimeError):
    """Model configuration, transport, or response failure."""


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Keep the credential scoped to the configured endpoint.
        return None


def _configured_model():
    # The preregistration config uses a flat, unquoted model scalar.
    match = re.search(r"^model:[ \t]*([^#\r\n]+)", CONFIG.read_text(encoding="utf-8"), re.M)
    return match[1].strip() if match else ""


def call_model(messages):
    """Return the provider's raw assistant text for the harness to parse."""
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise ModelError("OPENAI_API_KEY is required")
    model = os.getenv("OPENAI_MODEL", "").strip() or _configured_model()
    if not model or model.upper() == "TBD":
        raise ModelError("OPENAI_MODEL is required until config.yaml names a model")
    base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    payload = {"model": model, "messages": messages, "temperature": 0}
    try:
        request = Request(
            f"{base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        with build_opener(_NoRedirect()).open(request, timeout=60) as response:
            content = json.load(response)["choices"][0]["message"]["content"]
    except HTTPError as exc:
        exc.close()
        raise ModelError(f"Model endpoint returned HTTP {exc.code}") from None
    except (URLError, OSError):
        raise ModelError("Could not reach model endpoint") from None
    except (ValueError, KeyError, IndexError, TypeError):
        raise ModelError("Invalid model endpoint or chat-completions response") from None
    if not isinstance(content, str):
        raise ModelError("Model response did not contain assistant text")
    return content
