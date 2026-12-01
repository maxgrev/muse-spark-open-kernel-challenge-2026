"""E2E TIR API client for the cloud session (no SSH here).

Credentials: the API key and the auth token of one E2E token pair.
- Default: both from the environment (E2E_API_KEY in the query string, E2E_AUTH_TOKEN as the Bearer header).
  Since Nov 15, 20:38 UTC the session's network proxy also holds the read/write Auth Token as a network secret
  for api.e2enetworks.com and overwrites the Authorization header with it on every call, so the token in the
  environment only matters as a placeholder; the API key must still be the new pair's key. (The proxy keeps one
  secret per host, and E2E's write rights hang on the API key: the new token with the old read-only key still
  gets 403 on creates. Tested Nov 15.)
- E2E_VIA_PROXY=1: send placeholders only (x-api-key and Authorization); works only if the proxy injects both.
E2E_PROJECT_ID defaults to the project seen on Nov 14. Nothing here prints key material: provider error bodies
can echo the API key, so they are redacted.
"""
import http.client
import json
import os
import urllib.error
import urllib.parse
import urllib.request

BASE = 'https://api.e2enetworks.com/myaccount/api/v1/gpu'
LOCATION = os.environ.get('E2E_LOCATION', 'Chennai')


class E2EError(RuntimeError):
    pass


VIA_PROXY = os.environ.get('E2E_VIA_PROXY', '0') == '1'
PLACEHOLDER = 'proxy-injected'


def _keys():
    if VIA_PROXY:
        return PLACEHOLDER, PLACEHOLDER
    key, token = os.environ.get('E2E_API_KEY'), os.environ.get('E2E_AUTH_TOKEN')
    if not key or not token:
        raise E2EError('E2E_API_KEY / E2E_AUTH_TOKEN are not in the environment')
    return key.strip(), token.strip()


def call(method, path, body=None, project=None, timeout=60, raw=False):
    """One API call. Returns the envelope's data (or the whole answer with raw=True)."""
    key, token = _keys()
    query = {'location': LOCATION} if VIA_PROXY else {'apikey': key, 'location': LOCATION}
    project = project if project is not None else os.environ.get('E2E_PROJECT_ID', '19342')
    if project:
        query['project_id'] = project
    url = BASE + path + ('&' if '?' in path else '?') + urllib.parse.urlencode(query)
    req = urllib.request.Request(url, method=method, data=json.dumps(body).encode() if body is not None else None,
                                 headers={'Authorization': 'Bearer ' + token, 'x-api-key': key,
                                          'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            answer = json.load(response)
    except urllib.error.HTTPError as error:
        detail = ''
        try:
            text = error.read().decode('utf-8', 'replace')
            for secret in (key, token):
                if secret != PLACEHOLDER:
                    text = text.replace(secret, '<redacted>')
            detail = text[:600]
        except Exception:
            pass
        raise E2EError('E2E HTTP %s on %s %s: %s' % (error.code, method, path.split('?')[0], detail)) from None
    except (urllib.error.URLError, OSError, http.client.HTTPException) as error:
        raise E2EError('E2E network request failed: %s' % type(error).__name__) from None
    except (ValueError, UnicodeError):
        raise E2EError('E2E returned malformed JSON') from None
    if raw:
        return answer
    if not isinstance(answer, dict):
        raise E2EError('E2E returned an invalid envelope')
    if answer.get('errors') or answer.get('code', 200) not in (200, 201, 202):
        text = json.dumps({k: answer.get(k) for k in ('code', 'errors', 'message')})
        for secret in (key, token):
            if secret != PLACEHOLDER:
                text = text.replace(secret, '<redacted>')
        raise E2EError('E2E declined %s %s: %s' % (method, path.split('?')[0], text[:600]))
    return answer.get('data')


def fetch_presigned(url, limit=65536, timeout=30):
    """GET one presigned object-store address E2E gave us (it carries its own short-lived signature; no key of ours is
    sent). Returns at most LIMIT bytes of text. Only E2E's object store is allowed."""
    host = urllib.parse.urlparse(url).netloc
    if not host.endswith('objectstore.e2enetworks.net'):
        raise E2EError('not an E2E object-store address')
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method='GET'), timeout=timeout) as response:
            return response.read(limit).decode('utf-8', 'replace')
    except urllib.error.HTTPError as error:
        raise E2EError('object store HTTP %s' % error.code) from None
    except (urllib.error.URLError, OSError, http.client.HTTPException) as error:
        raise E2EError('object store request failed: %s' % type(error).__name__) from None
