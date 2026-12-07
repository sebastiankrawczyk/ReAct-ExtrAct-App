"""The OpenRouter key: pasted, taken from OPENROUTER_API_KEY, or got with "Connect with OpenRouter" (OAuth PKCE, S256).

It lives in the session only. It goes into a run's subprocess environment (runner.environment); it is never written to
disk, logged or shown.
"""

import base64
import hashlib
import os
import secrets
import time
from urllib.parse import urlencode

import httpx
import streamlit as st

AUTH_URL, KEYS_URL, PKCE_TTL = "https://openrouter.ai/auth", "https://openrouter.ai/api/v1/auth/keys", 600


def pkce_pair() -> tuple[str, str]:
    """(code_verifier, S256 code_challenge), both base64url without padding."""
    verifier = secrets.token_urlsafe(64)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    return verifier, challenge


@st.cache_resource
def pkce_states() -> dict:
    """state -> (verifier, created): in-process, so it survives the redirect's new browser session."""
    return {}


def new_state(store: dict, now: float | None = None) -> tuple[str, str]:
    """A fresh state with its verifier stored (expired ones purged): (state, challenge)."""
    now = time.time() if now is None else now
    for s in [s for s, (_, t) in store.items() if now - t > PKCE_TTL]:
        store.pop(s, None)
    verifier, challenge = pkce_pair()
    state = secrets.token_urlsafe(16)
    store[state] = (verifier, now)
    return state, challenge


def pop_verifier(store: dict, state: str, now: float | None = None) -> str | None:
    """The verifier of `state`, once, if not older than PKCE_TTL."""
    verifier, created = store.pop(state, (None, 0.0))
    return verifier if verifier and ((time.time() if now is None else now) - created) <= PKCE_TTL else None


def auth_url(callback: str, state: str, challenge: str) -> str:
    """OpenRouter returns `state` unchanged, with `code`, as query parameters of the callback."""
    q = {"callback_url": callback, "code_challenge": challenge, "code_challenge_method": "S256", "state": state}
    return f"{AUTH_URL}?{urlencode(q)}"


def post(url: str, client: httpx.Client | None, timeout: float, **kw) -> httpx.Response:
    """POST with the given client, or with a fresh one that is closed afterwards."""
    if client is not None:
        return client.post(url, **kw)
    with httpx.Client(timeout=timeout) as c:
        return c.post(url, **kw)


def exchange_code(code: str, verifier: str, client: httpx.Client | None = None) -> str:
    """POST /auth/keys: the code and verifier for a user API key. Raises RuntimeError (no reply body echoed)."""
    body = {"code": code, "code_verifier": verifier, "code_challenge_method": "S256"}
    try:
        r = post(KEYS_URL, client, 30, json=body)
    except httpx.HTTPError as e:
        raise RuntimeError(f"OpenRouter unreachable: {type(e).__name__}") from None
    if r.status_code != 200:
        raise RuntimeError(f"OpenRouter refused the code (HTTP {r.status_code})")
    key = (r.json() or {}).get("key")
    if not key:
        raise RuntimeError("OpenRouter replied without a key")
    return key


def current_key() -> str:
    if st.session_state.get("key_cleared"):
        return st.session_state.get("openrouter_key", "")
    return st.session_state.get("openrouter_key") or os.environ.get("OPENROUTER_API_KEY", "")


def _take_key() -> None:
    st.session_state.openrouter_key, st.session_state.key_cleared = st.session_state.key_input.strip(), False
    st.session_state.key_input = ""


def _clear_key() -> None:
    st.session_state.update(openrouter_key="", key_cleared=True)


def oauth_callback() -> None:
    """?code=…&state=… after the OpenRouter redirect: exchange, keep the key in the session, clear the URL."""
    qp = st.query_params
    if "code" not in qp:
        return
    code, state = qp.get("code", ""), qp.get("state", "")
    for k in ("code", "state"):
        qp.pop(k, None)
    verifier = pop_verifier(pkce_states(), state)
    if not verifier:
        st.session_state.oauth_status = ("error", "OpenRouter login expired or unknown (state); connect again")
        return
    try:
        st.session_state.openrouter_key, st.session_state.key_cleared = exchange_code(code, verifier), False
        st.session_state.oauth_status = ("success", "Connected with OpenRouter")
    except RuntimeError as e:
        st.session_state.oauth_status = ("error", str(e))


def key_block() -> None:
    """The sidebar's key in a quiet expander: the badge, Clear, the password field, and Connect with OpenRouter.
    It opens by itself whenever an OAuth status line is about to be shown."""
    status = st.session_state.pop("oauth_status", None)
    label = f"OpenRouter · {'connected' if current_key() else 'not connected'}"
    with st.expander(label, expanded=bool(status)):
        with st.container(key="apikey"):
            if current_key():
                st.badge("API key loaded", color="green", icon=":material/key:")
                st.button("Clear key", on_click=_clear_key, type="tertiary")
            st.text_input("OpenRouter API key", type="password", key="key_input", on_change=_take_key,
                          placeholder="paste to set or replace", help="Kept in this browser session only and never saved to disk.")  # fmt: skip
            if status:
                (st.success if status[0] == "success" else st.error)(status[1])
            if st.session_state.get("pkce", ("",))[0] not in pkce_states():  # new session, or used / expired
                st.session_state.pkce = new_state(pkce_states())
            state, challenge = st.session_state.pkce
            st.session_state.setdefault("callback_base", f"http://localhost:{st.get_option('server.port') or 8501}")
            base = st.session_state.callback_base
            st.link_button("Connect with OpenRouter", auth_url(base, state, challenge), type="primary", width="stretch")
            with st.popover("Callback URL", type="tertiary"):
                st.text_input("Callback base URL (this app's address)", key="callback_base")
                st.caption("Opens OpenRouter in a new tab; after login you land back here, in that tab, with the key loaded.")
            st.caption("Only needed to run new extractions. Saved results open without a key.")
