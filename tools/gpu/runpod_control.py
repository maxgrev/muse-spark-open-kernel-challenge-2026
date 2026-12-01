"""Narrow terminal status/start/stop for the current MSOKC workbench.

Reads the approved local credential without placing it in argv or output.
GraphQL operations follow Runpod's official manage-pods documentation.
"""
import argparse
import json
import os
from pathlib import Path
import re
import stat
import sys
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parent
PODS = ()  # set pod IDs via CLI/env when controlling a specific workbench
FIELDS = '''id name desiredStatus gpuCount costPerHr volumeInGb
runtime { uptimeInSeconds gpus { id gpuUtilPercent } ports {
ip isIpPublic privatePort publicPort type } }'''


KEY_FORM = r'rpa_[A-Za-z0-9_-]{24,}'


def credential():
    # Changed Nov 11 for batch_pod.py: with no runpod.env (a cloud session), read env RUNPOD_API_KEY.
    path = ROOT / 'runpod.env'
    if not os.path.lexists(path):
        key = os.environ.get('RUNPOD_API_KEY', '')
        if not re.fullmatch(KEY_FORM, key):
            raise RuntimeError('No credential: runpod.env is absent and RUNPOD_API_KEY is unset or malformed.')
        return key
    try:
        info = path.stat()
    except OSError:
        raise RuntimeError('Credential file is unreadable.') from None
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise RuntimeError('Credential file must belong to this user and be owner-only.')
    match = re.fullmatch(r'RUNPOD_API_KEY=(' + KEY_FORM + r')\n?', path.read_text())
    if not match:
        raise RuntimeError('Credential file format is invalid.')
    return match[1]


def api(query, variables, timeout=10):
    request = urllib.request.Request('https://api.runpod.io/graphql',
        data=json.dumps(dict(query=query, variables=variables)).encode(),
        headers={'Content-Type': 'application/json', 'Authorization': 'Bearer '+credential()},
        method='POST')
    # Do not follow redirects with the Authorization header.
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args):
            return None
    try:
        with urllib.request.build_opener(NoRedirect).open(request, timeout=timeout) as response:
            data = json.loads(response.read(1_000_001))
    except urllib.error.HTTPError as error:
        # Expose schema identifiers only, never arbitrary reflected values.
        identifiers = set(re.findall(r'\b[A-Za-z][A-Za-z0-9_]*\b', query))
        def input_keys(value):
            if isinstance(value, dict):
                for name, child in value.items():
                    identifiers.add(name)
                    input_keys(child)
            elif isinstance(value, list):
                for child in value:
                    input_keys(child)
        input_keys(variables)
        hints = []
        try:
            rejected = json.loads(error.read(65_536))
            for item in rejected.get('errors', []):
                for identifier in re.findall(r'"([A-Za-z][A-Za-z0-9_]{0,63})"', str(item.get('message', ''))):
                    if identifier in identifiers or identifier.endswith('Input'):
                        hints.append(identifier)
        except (ValueError, AttributeError, OSError):
            pass
        raise RuntimeError(f'Provider HTTP {error.code}; schema identifiers: '+','.join(sorted(set(hints)))) from None
    except (urllib.error.URLError, ValueError, OSError):
        raise RuntimeError('Provider request failed; credential and response withheld.') from None
    if data.get('errors'):
        # Fixed text: arbitrary provider errors can contain reflected input.
        messages = ' '.join(str(e.get('message', '')) for e in data['errors'] if isinstance(e, dict)).lower()
        tags = [tag for tag, pattern in (
            ('capacity', r'not enough|not available|unavailable|zero gpu|no gpu|not have.*gpu'),
            ('gpu-count-schema', r'unknown.*gpucount|field.*gpucount|argument.*gpucount'),
            ('balance', r'insufficient.*(?:credit|balance|fund)'),
            ('permission', r'permission|unauthorized|forbidden'),
            ('schema', r'unknown|not defined|cannot query|validation|variable|input type'),
            ('cuda', r'cuda'),
            ('disk', r'volume|disk|storage'),
            ('image', r'image|container'),
            ('gpu-capacity', r'gpu|instance|capacity|stock'),
        ) if re.search(pattern, messages)]
        raise RuntimeError('Provider rejected the operation; no state change confirmed. Categories: '+','.join(tags))
    if not isinstance(data.get('data'), dict):
        raise RuntimeError('Provider did not return the expected object.')
    return data['data']


def status(pod_id):
    result = api('query($id:String!){pod(input:{podId:$id}){'+FIELDS+'}}', {'id': pod_id})['pod']
    if result is not None and result.get('id') != pod_id:
        raise RuntimeError('Provider pod identity mismatch.')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('status', 'start', 'stop'))
    parser.add_argument('--pod-id', choices=PODS)
    parser.add_argument('--gpu-count', type=int, choices=(0, 1), default=1)
    args = parser.parse_args()
    if args.action == 'status':
        print(json.dumps([status(p) for p in ((args.pod_id,) if args.pod_id else PODS)], indent=2))
        return
    if not args.pod_id:
        parser.error('--pod-id is required for a mutation')
    if args.action == 'start':
        operation = 'podResume'
        query = 'mutation($id:String!,$count:Int!){podResume(input:{podId:$id,gpuCount:$count}){id desiredStatus costPerHr}}'
        variables = {'id': args.pod_id, 'count': args.gpu_count}
    else:
        operation = 'podStop'
        query = 'mutation($id:String!){podStop(input:{podId:$id}){id desiredStatus}}'
        variables = {'id': args.pod_id}
    result = api(query, variables)[operation]
    if not isinstance(result, dict) or result.get('id') != args.pod_id:
        raise RuntimeError('Mutation response did not confirm the requested pod identity.')
    print(json.dumps(dict(request_acknowledged=result, runtime_verified=False), indent=2))


if __name__ == '__main__':
    try:
        main()
    except RuntimeError as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(2)
