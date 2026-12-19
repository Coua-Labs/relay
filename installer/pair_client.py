"""Private pairing-code format and connectivity on the guest PC."""

import base64
import binascii
import json
import os
import re
import ssl
import subprocess
from urllib.parse import urlsplit

from assets import Authority, SetupError, origin


PREFIX = "relay-pair:"


def share_url(value):
    if not value:
        return None
    parts = urlsplit(value)
    if (parts.scheme != "https" or parts.netloc not in ("login.tailscale.com", "console.tailscale.com")
            or not re.fullmatch(r"/(?:(?:admin/)?(?:machines/)?)?(?:invite|share)(?:/[^?#\s]+)?", parts.path)
            or not (parts.query or parts.path.rstrip("/").rsplit("/", 1)[-1] not in ("invite", "share"))
            or parts.fragment or len(value) > 1024):
        raise SetupError("Paste the private device-share link copied from Tailscale Machines.")
    return value


def encode(value):
    return PREFIX + base64.urlsafe_b64encode(json.dumps(value, separators=(",", ":")).encode()).decode().rstrip("=")


def decode(text):
    try:
        prefix = PREFIX if text.startswith(PREFIX) else "se315-pair:"
        if not text.startswith(prefix) or len(text) > 13000:
            raise ValueError
        encoded = text[len(prefix):]
        value = json.loads(base64.b64decode(encoded + "=" * (-len(encoded) % 4), altchars=b"-_", validate=True))
        value["url"] = origin(value["url"])
        for field, pattern in (("secret", r"[A-Za-z0-9_-]{43}"), ("job", r"[a-f0-9]{24}"),
                               ("image_id", r"sha256:[a-f0-9]{64}")):
            if not re.fullmatch(pattern, value[field]):
                raise ValueError
        if ca := value.get("ca"):
            if (len(ca) > 5000 or ca.count("-----BEGIN CERTIFICATE-----") != 1
                    or ca.count("-----END CERTIFICATE-----") != 1):
                raise ValueError
            ssl.PEM_cert_to_DER_cert(ca.strip())
        if value.get("share") and not urlsplit(value["url"]).hostname.lower().endswith(".ts.net"):
            raise ValueError
        value["share"] = share_url(value.get("share"))
        return value
    except (ValueError, TypeError, KeyError, AttributeError, binascii.Error, SetupError):
        raise SetupError("Paste the complete private Relay pairing link.") from None


class PairClient(Authority):
    def __init__(self, link, ca, device=None):
        self.auth = link["secret"] + ("." + device if device else "")
        super().__init__({"url": link["url"], "token": self.auth}, ca, pin=True)

    def open(self, route, offset=0, value=None, timeout=40):
        if route.startswith("/artifact/"):
            route = "/pairing" + route
        return super().open(route, offset, value, timeout)


def certificate(link, state_dir):
    if not link.get("ca"):
        return None
    folder = state_dir / "private"
    folder.mkdir(mode=0o700, exist_ok=True)
    target = folder / ("route-" + link["job"] + ".pem")
    target.write_text(link["ca"], encoding="ascii")
    return target


def probe_container(runtime, link, client, ca, windows):
    flags = [] if windows else ["--network", "host"]
    if ca:
        flags += ["--mount", f"type=bind,source={ca},target=/relay-ca.pem,readonly",
                  "--env", "SSL_CERT_FILE=/relay-ca.pem"]
    # Send credentials through the container environment and suppress network tracebacks.
    code = (
        "import json,os,ssl,urllib.request as u\n"
        "class NoRedirect(u.HTTPRedirectHandler):\n"
        " def redirect_request(self,*args): return None\n"
        "pin=os.environ.get('SSL_CERT_FILE')\n"
        "ctx=ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT) if pin else ssl.create_default_context()\n"
        "if pin: ctx.load_verify_locations(cafile=pin)\n"
        "req=u.Request(os.environ['PILOT_URL']+'/pairing/preview',headers={'Authorization':'Bearer '+os.environ['PILOT_TOKEN']})\n"
        "op=u.build_opener(u.ProxyHandler({}),u.HTTPSHandler(context=ctx),NoRedirect())\n"
        "assert json.load(op.open(req,timeout=20))['manifest']['job']==os.environ['PILOT_JOB']"
    )
    keys = ("PILOT_URL", "PILOT_TOKEN", "PILOT_JOB")
    env = dict(os.environ, **dict(zip(keys, (link["url"], client.auth, link["job"]))))
    command = [*runtime.command, "run", "--rm", "--pull", "never", "--log-driver", "none", *flags,
               *(argument for key in keys for argument in ("--env", key)),
               link["image_id"], "python", "-c", code]
    try:
        result = subprocess.run(command, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=35)
    except (OSError, subprocess.TimeoutExpired):
        result = None
    if result is None or result.returncode:
        raise SetupError("The app reached the host, but the verified worker container could not. Check Docker DNS and the private tunnel. Retry the same link.")
