"""Which annotation contexts this segmentation server is local to, asked of the Identity server.

The server authenticates as the shared "segmentation" OAuth client (client credentials, ``Viking.Annotation`` scope)
and calls ``Permissions/AssignedAnnotationContexts?service=<name>``, which answers with every context reached from
the assigned resources of the SegmentationService resource named ``<name>``. This mirrors the correction service's
IdentityAssignmentClient (Servers/GrpcSectionCorrectionService).

The list is refreshed every ``refresh_seconds``, and sooner (at most once a minute) when a stream names a context
the last list did not have, so a context made local in Identity is picked up without a restart. A failed refresh
keeps the previous list.

The client secret and the token travel only over https (a plain-http Identity URL is accepted for a loopback host
only), and the calls follow no redirects, so neither can be forwarded to another address.
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import logging
import os
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Callable, Dict, Optional

from segmentation_server.user_agent import USER_AGENT

logger = logging.getLogger(__name__)

DEFAULT_CLIENT_ID = "segmentation"
# Refresh intervals and the HTTP timeout: operator settings (set per host); the timeout protects the service.
DEFAULT_REFRESH_SECONDS = 600.0
# How soon an unknown context id may trigger another refresh.
UNKNOWN_CONTEXT_REFRESH_SECONDS = 60.0
_TIMEOUT_SECONDS = 30.0

# (url, form or None, headers) -> response body. Injected in tests.
HttpCall = Callable[[str, Optional[Dict[str, str]], Dict[str, str]], bytes]


@dataclass(frozen=True)
class LocalContext:
    """One annotation context this server reads tiles for."""

    annotation_context_id: int
    name: str
    # The context's VikingXML URL.
    endpoint: str
    # The default context of the context's annotation database (Identity's databaseDefaultContextId), 0 for none.
    database_default_context_id: int = 0


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuses every redirect: urllib would otherwise copy the Authorization header to the new address."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        return None  # urllib then raises HTTPError with the 3xx status


_OPENER = urllib.request.build_opener(_NoRedirect)


def _http_call(url: str, form: Optional[Dict[str, str]], headers: Dict[str, str]) -> bytes:
    data = urllib.parse.urlencode(form).encode("ascii") if form is not None else None
    headers = {"User-Agent": USER_AGENT, **headers}
    request = urllib.request.Request(url, data=data, headers=headers, method="POST" if form is not None else "GET")
    with _OPENER.open(request, timeout=_TIMEOUT_SECONDS) as response:
        return response.read()


def is_secure_identity_url(url: str) -> bool:
    """True for an https URL, or a plain-http one whose host is loopback (tests, a local Identity)."""
    parts = urllib.parse.urlsplit(url)
    scheme = parts.scheme.lower()
    if scheme == "https":
        return bool(parts.hostname)
    if scheme != "http" or not parts.hostname:
        return False
    if parts.hostname.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(parts.hostname).is_loopback
    except ValueError:
        return False


def _with_slash(url: str) -> str:
    return url if url.endswith("/") else url + "/"


@dataclass(frozen=True)
class IdentityOptions:
    endpoint: str
    api_endpoint: str
    client_id: str
    client_secret: str
    service_name: str

    @classmethod
    def from_env(cls) -> Optional["IdentityOptions"]:
        """The options from ``VIKING_IDENTITY_URL``, ``VIKING_SEGMENTATION_CLIENT_SECRET`` and
        ``SEGMENTATION_IDENTITY_SERVICE``, or None when any of the three is unset, or when an Identity URL is not
        https (see :func:`is_secure_identity_url`)."""
        endpoint = os.environ.get("VIKING_IDENTITY_URL", "").strip()
        secret = os.environ.get("VIKING_SEGMENTATION_CLIENT_SECRET", "").strip()
        name = os.environ.get("SEGMENTATION_IDENTITY_SERVICE", "").strip()
        if not (endpoint and secret and name):
            return None
        api_endpoint = os.environ.get("VIKING_IDENTITY_API_URL", "").strip() or endpoint
        for variable, url in (("VIKING_IDENTITY_URL", endpoint), ("VIKING_IDENTITY_API_URL", api_endpoint)):
            if not is_secure_identity_url(url):
                logger.error("%s is not an https URL; Identity is off, so the client secret is never sent in clear",
                             variable)
                return None
        return cls(
            endpoint=endpoint,
            api_endpoint=api_endpoint,
            client_id=os.environ.get("VIKING_SEGMENTATION_CLIENT_ID", "").strip() or DEFAULT_CLIENT_ID,
            client_secret=secret,
            service_name=name,
        )


class IdentityAssignments:
    """The local annotation contexts by id, refreshed from Identity in the background of the calls that need them."""

    def __init__(
        self,
        options: IdentityOptions,
        http_call: HttpCall = _http_call,
        refresh_seconds: float = DEFAULT_REFRESH_SECONDS,
        time_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self._options = options
        self._http_call = http_call
        self._refresh_seconds = refresh_seconds
        self._time_fn = time_fn
        self._contexts: Dict[int, LocalContext] = {}
        self._fetched_at: Optional[float] = None
        self._attempted_at: Optional[float] = None
        self._lock = asyncio.Lock()

    def fetch(self) -> Dict[int, LocalContext]:
        """Ask Identity for the local contexts now. Blocking; raises on any failure."""
        options = self._options
        token_body = self._http_call(
            urllib.parse.urljoin(_with_slash(options.endpoint), "connect/token"),
            {
                "grant_type": "client_credentials",
                "client_id": options.client_id,
                "client_secret": options.client_secret,
                "scope": "Viking.Annotation",
            },
            {"Accept": "application/json"},
        )
        token = json.loads(token_body)["access_token"]
        url = urllib.parse.urljoin(
            _with_slash(options.api_endpoint),
            "Permissions/AssignedAnnotationContexts?service=" + urllib.parse.quote(options.service_name, safe=""),
        )
        rows = json.loads(self._http_call(url, None, {"Accept": "application/json", "Authorization": f"Bearer {token}"}))
        contexts: Dict[int, LocalContext] = {}
        for row in rows:
            lowered = {str(key).lower(): value for key, value in row.items()}
            context_id = int(lowered.get("annotationcontextid") or 0)
            endpoint = lowered.get("endpoint")
            if context_id > 0 and endpoint:
                contexts[context_id] = LocalContext(
                    context_id,
                    str(lowered.get("name") or ""),
                    str(endpoint),
                    int(lowered.get("databasedefaultcontextid") or 0),
                )
        return contexts

    async def get(self, annotation_context_id: int) -> Optional[LocalContext]:
        """The local context with this id, or None when this server is not local to it."""
        now = self._time_fn()
        stale = self._fetched_at is None or now - self._fetched_at >= self._refresh_seconds
        unknown = annotation_context_id not in self._contexts
        recently_tried = self._attempted_at is not None and now - self._attempted_at < UNKNOWN_CONTEXT_REFRESH_SECONDS
        if (stale or unknown) and not recently_tried:
            await self._refresh()
        return self._contexts.get(annotation_context_id)

    async def contexts(self) -> Dict[int, LocalContext]:
        """Every local context by id, refreshed first when the list is stale."""
        now = self._time_fn()
        stale = self._fetched_at is None or now - self._fetched_at >= self._refresh_seconds
        recently_tried = self._attempted_at is not None and now - self._attempted_at < UNKNOWN_CONTEXT_REFRESH_SECONDS
        if stale and not recently_tried:
            await self._refresh()
        return dict(self._contexts)

    async def _refresh(self) -> None:
        async with self._lock:
            now = self._time_fn()
            if self._attempted_at is not None and now - self._attempted_at < UNKNOWN_CONTEXT_REFRESH_SECONDS:
                return
            self._attempted_at = now
            try:
                contexts = await asyncio.get_running_loop().run_in_executor(None, self.fetch)
            except Exception as e:
                logger.warning(
                    "Identity refresh of local contexts for %s failed (%s); keeping %d known",
                    self._options.service_name,
                    e,
                    len(self._contexts),
                )
                return
            self._contexts = contexts
            self._fetched_at = now
            logger.info(
                "Segmentation service %s is local to %d annotation context(s): %s",
                self._options.service_name,
                len(contexts),
                ", ".join(sorted(c.name for c in contexts.values())) or "none",
            )
