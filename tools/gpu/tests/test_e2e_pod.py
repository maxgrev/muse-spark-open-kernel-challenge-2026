"""Tests for e2e_pod.py: the E2E (TIR) queue pod launcher. No network: e2e_api.call is a fake of the API, the pod's
runner is a fake behind bp.proxy_get, and the start script runs under bash in a temp folder with a fake runner.

  python3 -m unittest tools/gpu/tests/test_e2e_pod.py -v
"""
import contextlib
import gzip
import base64
import hashlib
import hmac
import io
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

GPU = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GPU))

import batch_pod as bp  # noqa: E402
import e2e_api  # noqa: E402
import e2e_pod  # noqa: E402
import job_record  # noqa: E402
import pod_queue  # noqa: E402
import queue_pod as qp  # noqa: E402
import vast_pod as vp  # noqa: E402

API_KEY, AUTH_TOKEN = 'k' * 40, 't' * 60
HF_TOKEN = 'hf_' + 'Ab1' * 12
SECRET = '9f' * 32
PUBKEY = 'ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIPlaceholderPlaceholderPlaceholder1234 test@host'
RV_TAG = '0123456789abcdef0123456789abcdef'


def sku(sku_id, gpus, price_id, price, **extra):
    entry = dict(sku_id=sku_id, gpu=str(gpus), gpu_card_type='H200', is_active=True, is_inventory_available=True,
                 series='SPOT_INSTANCE', plans=[dict(sku_item_price_id=price_id, sku_type='hourly', unit_price=price,
                                                     currency='USD', is_active=True)])
    entry.update(extra)
    return entry


def catalog(**changes):
    entries = {1: sku(327, 1, 3828, 1.0), 2: sku(328, 2, 3830, 2.0), 4: sku(329, 4, 3832, 4.0),
               8: sku(330, 8, 3834, 8.0)}
    for gpus, extra in changes.items():
        entries[int(gpus.lstrip('g'))].update(extra)
    return {'SPOT_INSTANCE': list(entries.values()), 'ON_DEMAND': [sku(1, 1, 1, 5.29, series='ON_DEMAND')]}


class FakeGuard:
    pid = 424242

    def __init__(self):
        self.terminated = False

    def poll(self):
        return 0 if self.terminated else None

    def terminate(self):
        self.terminated = True

    kill = terminate

    def wait(self, timeout=None):
        return 0


class FakeE2E:
    """The E2E API as e2e_api.call returns it, and the runner behind bp.proxy_get."""

    def __init__(self, cat=None):
        self.calls = []
        self.catalog = cat or catalog()
        self.notebooks = {}
        self.scripts = {}
        self.datasets = [dict(id=77, name='msokc-rv')]
        self.keys = [dict(id=5, label='msokc-queue-aa', ssh_key=PUBKEY)]
        self.groups = [dict(id=55, name='ssh', is_ssh_security_group=True)]
        self.apps = [dict(id=1, name='base_os', is_ssh_required=True), dict(id=2, name='jupyter')]
        self.objects = []
        self.read_only = False
        self.stop_errors = 0
        self.ghost_reads = 0
        self.never_gone = False
        self.list_shape = 'list'
        self.create_mode = 'ok'
        self.spot = True
        self.price = None
        self.image = None
        self.ready_queue = ['waiting', 'ready']
        self.resize_queue = ['stopped', 'stopped', 'waiting', 'ready']
        self.reclaim_after = None
        self.jobs = []
        self.next_id = 30301
        self.next_script = 912
        self.clock = int(time.time())
        self.bodies = []
        self.actions = []

    # the API

    def call(self, method, path, body=None, **kw):
        base, _, query = path.partition('?')
        self.calls.append((method, base, body))
        if self.read_only and method != 'GET':
            raise e2e_api.E2EError('E2E HTTP 403 on %s %s: {"detail": "a required role is missing"}' % (method, base))
        if method == 'GET':
            return self.get(base, query)
        return self.change(method, base, query, body)

    def get(self, base, query):
        if base == '/gpu_service/sku/':
            return self.catalog
        if base == '/gpu_service/image_apps/':
            return self.apps
        if base == '/ssh_keys/':
            return list(self.keys)
        if base == '/security_groups/':
            return list(self.groups)
        if base == '/datasets/':
            return list(self.datasets)
        m = re.fullmatch(r'/datasets/(\d+)/objects/', base)
        if m:
            return [dict(name=n, size=0) for n in self.objects]
        if base == '/notebooks/init-script/':
            return [dict(id=i, name=s['name']) for i, s in self.scripts.items()]
        if base == '/notebooks/':
            return self.listing()
        m = re.fullmatch(r'/notebooks/(\d+)/', base)
        if m:
            nb = self.notebooks.get(m.group(1))
            if nb is None or nb.get('deleting'):
                raise e2e_api.E2EError('E2E HTTP 404 on GET %s: not found' % base)
            self.advance(nb)
            return self.details(nb)
        raise AssertionError('unexpected GET %s' % base)

    def listing(self):
        shown = []
        for key, nb in list(self.notebooks.items()):
            if nb.get('deleting'):
                if nb['ghost'] > 0 and not self.never_gone or self.never_gone:
                    nb['ghost'] -= 1
                    shown.append(dict(id=nb['id'], name=nb['name'], status='terminating'))
                else:
                    del self.notebooks[key]
            else:
                shown.append(dict(id=nb['id'], name=nb['name'], status=nb['status']))
        if self.list_shape == 'dict':
            return {'results': shown, 'total': len(shown)}
        if self.list_shape == 'odd':
            return {'weird': shown}
        return shown

    def change(self, method, base, query, body):
        if base == '/ssh_keys/' and method == 'POST':
            self.keys.append(dict(id=9, label=body['label'], ssh_key=body['ssh_key']))
            return {'id': 9}
        if base == '/datasets/' and method == 'POST':
            self.datasets.append(dict(id=78, name=body['name']))
            return {'id': 78}
        if base == '/notebooks/init-script/' and method == 'POST':
            script_id = self.next_script
            self.next_script += 1
            self.scripts[script_id] = dict(name=body['name'], text=body['init_script'])
            return {'id': script_id}
        m = re.fullmatch(r'/notebooks/init-script/(\d+)/', base)
        if m and method == 'PUT':
            if int(m.group(1)) not in self.scripts:
                raise e2e_api.E2EError('E2E HTTP 404 on PUT %s: not found' % base)
            self.scripts[int(m.group(1))].update(name=body['name'], text=body['init_script'])
            return None
        if m and method == 'DELETE':
            if int(m.group(1)) not in self.scripts:
                raise e2e_api.E2EError('E2E HTTP 404 on DELETE %s: not found' % base)
            del self.scripts[int(m.group(1))]
            return None
        if base == '/notebooks/' and method == 'POST':
            return self.create(body)
        m = re.fullmatch(r'/notebooks/(\d+)/actions/', base)
        if m and method == 'PUT':
            nb = self.notebooks.get(m.group(1))
            if nb is None:
                raise e2e_api.E2EError('E2E HTTP 404 on PUT %s: not found' % base)
            self.actions.append(query)
            if 'Stop' in query:
                if self.stop_errors > 0:
                    self.stop_errors -= 1
                    raise e2e_api.E2EError('E2E HTTP 500 on PUT %s: try later' % base)
                nb['queue'] = ['stopping', 'stopped']
            elif 'Start' in query:
                if nb['status'] != 'stopped':
                    raise e2e_api.E2EError('E2E HTTP 412 on PUT %s: the container is not stopped' % base)
                nb['queue'] = list(self.ready_queue)
            return None
        m = re.fullmatch(r'/notebooks/(\d+)/', base)
        if m and method == 'PUT':
            nb = self.notebooks[m.group(1)]
            if nb['status'] != 'stopped':
                raise e2e_api.E2EError('E2E HTTP 412 on PUT %s: the container is not stopped' % base)
            plan = self.find_plan(body['sku_id'], body['sku_item_price_id'])
            nb.update(sku_id=body['sku_id'], price=plan['unit_price'], gpus=self.gpus_of(body['sku_id']),
                      queue=list(self.resize_queue))
            return None
        if m and method == 'DELETE':
            nb = self.notebooks.get(m.group(1))
            if nb is None:
                raise e2e_api.E2EError('E2E HTTP 404 on DELETE %s: not found' % base)
            if not nb.get('deleting'):
                nb.update(deleting=True, ghost=self.ghost_reads)
            return None
        raise AssertionError('unexpected %s %s' % (method, base))

    def find_plan(self, sku_id, price_id):
        for entry in self.catalog['SPOT_INSTANCE']:
            if entry['sku_id'] == sku_id:
                for plan in entry['plans']:
                    if plan['sku_item_price_id'] == price_id:
                        return plan
        raise AssertionError('no such plan %s %s' % (sku_id, price_id))

    def gpus_of(self, sku_id):
        return int([e for e in self.catalog['SPOT_INSTANCE'] if e['sku_id'] == sku_id][0]['gpu'])

    def create(self, body):
        self.bodies.append(body)
        if self.create_mode == 'error_none':
            raise e2e_api.E2EError('E2E HTTP 400 on POST /notebooks/: {"e2e_registry_image_url": "not an image"}')
        plan = self.find_plan(body['sku_id'], body['sku_item_price_id'])
        cid = str(self.next_id)
        self.next_id += 1
        script = self.scripts[body['init_script_id_list'][0]]['text']
        nb = dict(id=int(cid), name=body['name'], status='waiting', spot=self.spot, sku_id=body['sku_id'],
                  price=self.price if self.price is not None else plan['unit_price'],
                  image=self.image or body['e2e_registry_image_url'], disk=body['disk_size_in_gb'],
                  gpus=self.gpus_of(body['sku_id']), queue=list(self.ready_queue), reads_ready=0,
                  secret=re.search(r"export MSOKC_SECRET='?([0-9a-f]{64})", script).group(1),
                  pod=re.search(r"export MSOKC_RV_POD=(\S+)", script).group(1), phase=0)
        self.notebooks[cid] = nb
        if self.create_mode == 'unclear_exists':
            raise e2e_api.E2EError('E2E network request failed: TimeoutError')
        return {'id': int(cid), 'name': body['name']}

    def details(self, nb):
        return {'id': nb['id'], 'name': nb['name'], 'status': nb['status'], 'is_spot_instance': nb['spot'],
                'sku_details': {'specs': {'sku_id': nb['sku_id']},
                                'plan': {'unit_price': nb['price'], 'currency': 'USD'}},
                'e2e_registry_image_url': nb['image'], 'disk_size_in_gb': nb['disk'], 'public_ip': '10.1.2.3',
                'owner_email': 'someone@example.com'}

    def advance(self, nb):
        if nb['queue']:
            nb['status'] = nb['queue'].pop(0)
            if nb['status'] == 'ready':
                self.publish(nb)
        elif nb['status'] == 'ready' and self.reclaim_after is not None:
            nb['reads_ready'] += 1
            if nb['reads_ready'] > self.reclaim_after:
                nb['status'] = 'stopped'

    def publish(self, nb):
        nb['phase'] += 1
        host = 'phase-%d-gpus-%d' % (nb['phase'], nb['gpus'])
        url = 'https://%s.trycloudflare.com' % host
        self.clock += 5
        nb['url'] = url
        self.objects.append('rv__%s__%d__%s__%s' % (nb['pod'], self.clock, host, vp.tag(nb['secret'], url)))

    # the runner behind the tunnel

    def proxy_get(self, pod_id, path, secret, timeout=30, headers=None, limit=8 << 20):
        nb = self.notebooks.get(str(pod_id))
        if nb is None or nb.get('deleting') or nb['status'] != 'ready':
            return False, None, b''
        if nb.get('url') and vp.TUNNELS.get(str(pod_id)) != nb['url']:
            return False, None, b''  # a dead tunnel address
        if secret != nb['secret']:
            return True, 403, b'{}'
        n = nb['gpus']
        topo = {'gpus': n, 'all_pairs_nvlink': True} if n > 1 else None
        if path == '/status':
            return True, 200, json.dumps({'runner': 'batch_runner/1', 'state': 'serving', 'ram': {'MemTotal': 2000.0},
                                          'gpus': [{'name': 'NVIDIA H200'}] * n, 'topology': topo,
                                          'vast': {'topology': topo}}).encode()
        if path == '/jobs':
            return True, 200, json.dumps({'jobs': self.jobs}).encode()
        return True, 404, b'{}'

    def writes(self):
        return [c for c in self.calls if c[0] != 'GET']

    def add_notebook(self, name, status='ready', secret=SECRET):
        cid = str(self.next_id)
        self.next_id += 1
        self.notebooks[cid] = dict(id=int(cid), name=name, status=status, spot=True, sku_id=327, price=1.0,
                                   image=e2e_pod.IMAGE, disk=200, gpus=1, queue=[], reads_ready=0, secret=secret,
                                   pod='lab', phase=0)
        return cid


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.repo = self.root / 'repo'
        self.repo.mkdir()
        self.home = self.root / 'home'
        self.jobs_home = self.root / 'jobs'
        self.pubfile = self.root / 'key.pub'
        self.pubfile.write_text(PUBKEY + '\n')
        e2e_pod.STOPPING.clear()
        e2e_pod.OPEN.clear()
        vp.TUNNELS.clear()
        env = mock.patch.dict(os.environ, {'MSOKC_QUEUE_HOME': str(self.home), 'MSOKC_JOBS_HOME': str(self.jobs_home)})
        env.start()
        self.addCleanup(env.stop)
        self.fake = FakeE2E()
        self.guard = FakeGuard()
        self.printed = io.StringIO()

    def tearDown(self):
        e2e_pod.STOPPING.clear()
        e2e_pod.OPEN.clear()
        vp.TUNNELS.clear()
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        signal.signal(signal.SIGINT, signal.default_int_handler)
        del bp.SECRETS[:]
        self.tmp.cleanup()

    @contextlib.contextmanager
    def patched(self, fake=None, extra_env=None):
        fake = fake or self.fake
        env = {'E2E_API_KEY': API_KEY, 'E2E_AUTH_TOKEN': AUTH_TOKEN, 'MSOKC_QUEUE_HOME': str(self.home),
               'MSOKC_JOBS_HOME': str(self.jobs_home)}
        env.update(extra_env or {})
        with mock.patch.object(e2e_api, 'call', fake.call), mock.patch.object(bp, 'proxy_get', fake.proxy_get), \
                mock.patch.object(e2e_pod, 'arm_guard', lambda *a: self.guard), \
                mock.patch.object(e2e_pod, 'guard_pids', lambda n: []), \
                mock.patch.multiple(vp, POLL_SECONDS=0.01), \
                mock.patch.multiple(e2e_pod, READY_EVERY=0, TUNNEL_EVERY=0, STOP_EVERY=0, GONE_EVERY=0,
                                    DETAIL_PAUSE=0, SCRIPT_PAUSE=0, WATCH_SECONDS=0.02, API_EVERY=0.04, END_EARLY=0,
                                    STOP_WAIT=0.2, GONE_LIMIT=1, TUNNEL_GONE_LIMIT=1, STOPPED_LIMIT=2,
                                    READY_LIMIT=2, TUNNEL_LIMIT=2, DEAD_GRACE=0.2, MIN_MINUTES=0.05), \
                mock.patch.object(qp, 'REPO', self.repo), \
                mock.patch.dict(os.environ, env), \
                contextlib.redirect_stdout(self.printed), contextlib.redirect_stderr(self.printed):
            yield

    def start(self, *extra, gpus='1', minutes='5', name='lab'):
        return e2e_pod.main(['start', '--name', name, '--gpus', gpus, '--minutes', minutes,
                             '--ssh-key-file', str(self.pubfile), *extra])

    def agent(self, jobs=None, after=0.0):
        """Wait for pod.json, then ask the controller to stop."""
        def run():
            for _ in range(500):
                if qp.pod_file('lab').exists():
                    break
                time.sleep(0.02)
            if jobs:
                self.fake.jobs = jobs
            time.sleep(after)
            e2e_pod.STOPPING.append(1)
        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        return thread

    def records(self):
        return self.repo / 'results' / 'queue' / 'lab'

    def all_text(self):
        parts = [self.printed.getvalue()]
        for path in self.records().rglob('*'):
            if path.is_file():
                parts.append(path.read_text(errors='replace'))
        return '\n'.join(parts)


DONE_JOB = dict(id='j0001', who='lane-1', state='done', exit_code=0, seconds=1.0, out='o', cmd='true')


class PlanTests(unittest.TestCase):
    def test_takes_the_live_plan(self):
        plan = e2e_pod.choose_plan(catalog(), 8, 8.4)
        self.assertEqual((plan['sku_id'], plan['price_id'], plan['rate']), (330, 3834, 8.0))
        plan = e2e_pod.choose_plan(catalog(), 1, 1.05)
        self.assertEqual((plan['sku_id'], plan['price_id'], plan['rate']), (327, 3828, 1.0))

    def test_refuses_each_fault(self):
        cases = {'inactive': dict(is_active=False), 'out of stock': dict(is_inventory_available=False),
                 'H100': dict(gpu_card_type='H100'), 'series': dict(series='ON_DEMAND')}
        for word, change in cases.items():
            with self.subTest(word):
                with self.assertRaisesRegex(bp.Refused, word):
                    e2e_pod.choose_plan(catalog(g1=change), 1, 1.05)
        with self.assertRaisesRegex(bp.Refused, 'not within --max-rate'):
            e2e_pod.choose_plan(catalog(g1=dict(plans=[dict(sku_item_price_id=1, sku_type='hourly', unit_price=5.29,
                                                           currency='USD', is_active=True)])), 1, 1.05)
        with self.assertRaisesRegex(bp.Refused, 'no active hourly USD plan'):
            e2e_pod.choose_plan(catalog(g1=dict(plans=[dict(sku_item_price_id=1, sku_type='monthly', unit_price=1.0,
                                                           currency='USD', is_active=True)])), 1, 1.05)
        with self.assertRaisesRegex(bp.Refused, 'no active hourly USD plan'):
            e2e_pod.choose_plan(catalog(g1=dict(plans=[dict(sku_item_price_id=1, sku_type='hourly', unit_price=1.0,
                                                           currency='INR', is_active=True)])), 1, 1.05)
        with self.assertRaisesRegex(bp.Refused, 'no entry for 3 GPUs'):
            e2e_pod.choose_plan(catalog(), 3, 5)
        with self.assertRaisesRegex(bp.Refused, 'no SPOT_INSTANCE list'):
            e2e_pod.choose_plan({'ON_DEMAND': []}, 1, 5)

    def test_a_good_entry_wins_over_a_bad_one(self):
        cat = catalog()
        cat['SPOT_INSTANCE'].append(sku(900, 1, 9, 0.5, is_active=False))
        cat['SPOT_INSTANCE'].append(sku(901, 1, 10, 0.9, gpu_card_type='H100'))
        self.assertEqual(e2e_pod.choose_plan(cat, 1, 1.05)['sku_id'], 327)

    def test_disk_cost_by_the_month_quote(self):
        self.assertEqual(e2e_pod.disk_per_hour(200), 0)
        self.assertAlmostEqual(e2e_pod.disk_per_hour(900), 70 / 720)
        self.assertAlmostEqual(e2e_pod.disk_per_hour(550), 35 / 720)

    def test_cost_counts_each_phase(self):
        rec = dict(phases=[[1000, 1.0], [1600, 8.0]], disk_per_hour=0.5, created_epoch=1000)
        self.assertAlmostEqual(e2e_pod.cost_of(rec, 1600 + 3600), 1.0 * 600 / 3600 + 8.0 + 0.5 * 4200 / 3600)


class ParserTests(unittest.TestCase):
    def name(self, pod, when, host, secret=SECRET, url=None):
        url = url or 'https://%s.trycloudflare.com' % host
        return 'rv__%s__%d__%s__%s' % (pod, when, host, vp.tag(secret, url))

    def test_object_names_in_any_shape(self):
        n = 'rv__a__1700000000__aa-bb__' + RV_TAG
        for data in ([n], [{'name': n}], [{'key': n}], [{'object_name': n}], [{'Key': n}], [{'Key': 'dir/' + n}],
                     {'objects': [{'name': n}]}, {'results': [n]}, {'data': {'items': [n]}}, {'Contents': [{'Key': n}]}):
            with self.subTest(data=data):
                self.assertEqual(e2e_pod.object_names(data), [n])
        self.assertEqual(e2e_pod.object_names(None), [])
        self.assertEqual(e2e_pod.object_names({'odd': 3}), [])
        self.assertEqual(e2e_pod.object_names([{'size': 4}, 7]), [])

    def test_only_a_name_with_the_right_tag_counts(self):
        good = self.name('lab', 1700000100, 'aa-bb-cc')
        self.assertEqual(e2e_pod.newest_tunnel([good], SECRET, 'lab'), ('https://aa-bb-cc.trycloudflare.com', 1700000100))
        bad_tag = self.name('lab', 1700000200, 'dd-ee-ff', secret='11' * 32)
        other_url = self.name('lab', 1700000300, 'gg-hh-ii', url='https://zz-zz-zz.trycloudflare.com')
        other_pod = self.name('lab2', 1700000400, 'jj-kk-ll')
        junk = ['rv__lab__17__aa__x', 'notes.txt', 'rv__lab__1700000500__aa-bb__' + 'g' * 32, 'rv__LAB__1700000500__aa-bb__' + RV_TAG]
        self.assertEqual(e2e_pod.newest_tunnel([bad_tag, other_url, other_pod, *junk, good], SECRET, 'lab')[1],
                         1700000100)
        self.assertIsNone(e2e_pod.newest_tunnel([bad_tag, other_url, other_pod, *junk], SECRET, 'lab'))

    def test_newest_wins_and_old_ones_are_skipped(self):
        old, new = self.name('lab', 1700000100, 'aa-bb'), self.name('lab', 1700000900, 'cc-dd')
        self.assertEqual(e2e_pod.newest_tunnel([old, new], SECRET, 'lab')[0], 'https://cc-dd.trycloudflare.com')
        self.assertEqual(e2e_pod.newest_tunnel([new, old], SECRET, 'lab')[0], 'https://cc-dd.trycloudflare.com')
        self.assertIsNone(e2e_pod.newest_tunnel([old], SECRET, 'lab', since=1700000100 + e2e_pod.SKEW + 5))
        self.assertIsNotNone(e2e_pod.newest_tunnel([old], SECRET, 'lab', since=1700000100 + e2e_pod.SKEW - 5))

    def test_extract_id_and_rows(self):
        self.assertEqual(e2e_pod.extract_id({'id': 5}), '5')
        self.assertEqual(e2e_pod.extract_id({'notebook': {'id': 6}}), '6')
        self.assertEqual(e2e_pod.extract_id([{'id': 7}]), '7')
        self.assertIsNone(e2e_pod.extract_id({'name': 'x'}))
        self.assertIsNone(e2e_pod.extract_id(None))
        self.assertEqual(e2e_pod.rows({'results': [1]}), [1])
        self.assertIsNone(e2e_pod.rows({'x': [1]}))


class BodyTests(unittest.TestCase):
    def test_the_create_body_is_the_consoles(self):
        body = e2e_pod.create_body('msokc-lab', 200, 77, e2e_pod.IMAGE, 1, 327, 3828, PUBKEY, 55, 912)
        self.assertEqual(body, {
            'name': 'msokc-lab', 'cluster_type': 'tir-cluster', 'notebook_type': 'new', 'notebook_url': '',
            'disk_size_in_gb': 200, 'dataset_id_list': [], 'enable_ssh': False, 'add_ons': [],
            'is_pvc_encrypted': False, 'sfs_path': '/mnt/sfs', 'pfs_path': '/mnt/pfs', 'pfs_read_only': False,
            'instance_type': 'paid_usage', 'image_type': 'public', 'e2e_registry_image_url': e2e_pod.IMAGE,
            'app_id': 1, 'is_jupyterlab_enabled': False, 'sku_id': 327, 'sku_item_price_id': 3828,
            'public_key': [PUBKEY], 'security_group_id': 55, 'init_script_id_list': [912]})
        with mock.patch.object(e2e_pod, 'ATTACH_DATASET', True):  # the mount is opt-in: read-only and broken there (Nov 15)
            self.assertEqual(e2e_pod.create_body('msokc-lab', 200, 77, e2e_pod.IMAGE, 1, 327, 3828, PUBKEY, 55, 912)['dataset_id_list'], [77])
        self.assertEqual(e2e_pod.IMAGE, 'lmsysorg/sglang@sha256:f832b5c39559c9caa900b22ad37c76fcce66470676855c42052102c537812f1f')

    def test_details_checks(self):
        want = dict(rate=1.0, sku_id=327, image=e2e_pod.IMAGE)
        good = {'is_spot_instance': True, 'sku_details': {'specs': {'sku_id': 327}, 'plan': {'unit_price': 1.0, 'currency': 'USD'}},
                'e2e_registry_image_url': e2e_pod.IMAGE}
        self.assertEqual(e2e_pod.check_details(good, want), ([], []))
        self.assertEqual(e2e_pod.check_details(dict(good, e2e_registry_image_url='docker.io/' + e2e_pod.IMAGE), want), ([], []))
        self.assertEqual(len(e2e_pod.check_details(dict(good, is_spot_instance=False), want)[0]), 1)
        self.assertEqual(len(e2e_pod.check_details(dict(good, e2e_registry_image_url='x/y:z'), want)[0]), 1)
        bad_price = dict(good, sku_details={'specs': {'sku_id': 327}, 'plan': {'unit_price': 5.29, 'currency': 'USD'}})
        self.assertEqual(len(e2e_pod.check_details(bad_price, want)[0]), 1)
        self.assertEqual(e2e_pod.check_details({}, want)[1], ['is_spot_instance', 'the plan price', 'the image'])


class ScriptTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.env = qp.queue_env(SECRET, time.time() + 600, 10, 120, 8) + [('MSOKC_RV_POD', 'lab'), ('HF_TOKEN', HF_TOKEN)]
        self.script = e2e_pod.build_script(self.env)
        self.pids = []

    def tearDown(self):
        for pidfile in (self.root / 'home' / 'pids').glob('*.pid'):
            try:
                os.killpg(os.getpgid(int(pidfile.read_text())), signal.SIGKILL)
            except (OSError, ValueError):
                pass
        self.tmp.cleanup()

    def syntax(self, text):
        path = self.root / 'syntax.sh'
        path.write_text(text)
        done = subprocess.run(['bash', '-n', str(path)], capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)

    def test_bash_accepts_every_script(self):
        for text in (self.script, e2e_pod.RV_LOOP_SH, e2e_pod.REAPER_SH, e2e_pod.RUN_SH):
            self.syntax(text)

    def test_it_holds_every_env_variable(self):
        for key, value in self.env:
            with self.subTest(key):
                export = '' if key in e2e_pod.BIG else 'export '
                self.assertIn('%s%s=%s\n' % (export, key, shlex.quote(value)), self.script)
        self.assertIn('export HF_TOKEN=%s\n' % shlex.quote(HF_TOKEN), self.script)
        self.assertLess(len(self.script), 200_000)

    def test_the_same_env_gives_the_same_text(self):
        self.assertEqual(self.script, e2e_pod.build_script(list(self.env)))
        self.assertNotEqual(self.script, e2e_pod.build_script(self.env + [('MSOKC_X', '1')]))

    def test_the_runner_lives_in_the_workspace(self):
        for word in ('MSOKC_ROOT="$ROOT/job"', 'MSOKC_JOBS="$ROOT/queue"', 'MSOKC_KEEP="$ROOT/keep"',
                     'HF_HOME="$ROOT/keep/hf"', 'TORCH_EXTENSIONS_DIR', 'PATH=/opt/sglang/bin:/usr/local/cuda/bin:$PATH',
                     '/opt/nvidia/nvidia_entrypoint.sh', '/home/jovyan/msokc', '/datasets/msokc-rv'):
            self.assertIn(word, self.script)

    def run_script(self, bindir, extra=None):
        home = self.root / 'home'
        env = dict(os.environ, MSOKC_HOME=str(home), MSOKC_RV_DIR=str(self.root / 'rv'), MSOKC_PROC=str(self.root / 'proc'),
                   MSOKC_KILL='echo', MSOKC_ENTRY=str(self.root / 'none'), MSOKC_RV_EVERY='0.2',
                   PATH='%s:%s' % (bindir, os.environ['PATH']))
        env.update(extra or {})
        path = self.root / 'start.sh'
        path.write_text(self.script)
        return subprocess.run(['bash', str(path)], env=env, capture_output=True, text=True, timeout=30,
                              stdin=subprocess.DEVNULL)

    def wait_for(self, check, seconds=8):
        until = time.time() + seconds
        while time.time() < until:
            if check():
                return True
            time.sleep(0.05)
        return False

    def test_a_second_run_starts_no_second_runner(self):
        bindir = self.root / 'bin'
        bindir.mkdir()
        fake = bindir / 'python3'
        fake.write_text('#!/bin/bash\necho "$$ $*" >> "$MSOKC_HOME/starts"\n'
                        'echo "MSOKC-TUNNEL https://aaa-bbb-ccc-ddd.trycloudflare.com %s"\nexec sleep 300\n' % RV_TAG)
        fake.chmod(0o755)
        (self.root / 'rv').mkdir()
        home = self.root / 'home'
        start = time.monotonic()
        done = self.run_script(bindir)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertLess(time.monotonic() - start, 5, 'the script must return in seconds')
        starts = home / 'starts'
        self.assertTrue(self.wait_for(lambda: starts.exists() and len(starts.read_text().splitlines()) == 1))
        self.assertIn('queue_runner.py', starts.read_text())
        for name, source in (('batch_runner.py', 'batch_runner.py'), ('vast_runner.py', 'vast_runner.py'),
                             ('queue_runner.py', 'queue_runner.py')):
            self.assertEqual((home / 'job' / name).read_bytes(), (GPU / source).read_bytes(), name)
        # the address loop writes an empty object whose name carries the address and tag
        rv = self.root / 'rv'
        self.assertTrue(self.wait_for(lambda: any(p.name.startswith('rv__') for p in rv.iterdir())))
        names = [p.name for p in rv.iterdir()]
        self.assertEqual(len(names), 1)
        self.assertRegex(names[0], r'^rv__lab__\d{10}__aaa-bbb-ccc-ddd__%s$' % RV_TAG)
        self.assertEqual((rv / names[0]).stat().st_size, 0)
        # a second run, as at a restart of the start script: no second runner, the jobs folder stays
        (home / 'queue' / 'marker').write_text('x')
        runner_pid = int((home / 'pids' / 'runner.pid').read_text())
        done = self.run_script(bindir)
        self.assertEqual(done.returncode, 0, done.stderr)
        time.sleep(1.0)
        self.assertEqual(len(starts.read_text().splitlines()), 1)
        self.assertTrue((home / 'queue' / 'marker').exists())
        self.assertEqual(int((home / 'pids' / 'runner.pid').read_text()), runner_pid)
        self.assertEqual(len([p for p in rv.iterdir()]), 1)
        # after the runner dies (a restart of the container) the next run starts one and sets the old jobs aside
        os.killpg(os.getpgid(runner_pid), signal.SIGKILL)
        self.assertTrue(self.wait_for(lambda: subprocess.run(['flock', '-n', str(home / 'pids' / 'runner.lock'), 'true']).returncode == 0))
        done = self.run_script(bindir)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertTrue(self.wait_for(lambda: len(starts.read_text().splitlines()) == 2))
        self.assertFalse((home / 'queue' / 'marker').exists())
        self.assertTrue(list(home.glob('queue.old.*')))

    def test_the_address_loop_replaces_a_moved_tunnel(self):
        home = self.root / 'home'
        (home / 'pids').mkdir(parents=True)
        (self.root / 'rv').mkdir()
        log = self.root / 'runner.log'
        loop = self.root / 'rv_loop.sh'
        loop.write_text(e2e_pod.RV_LOOP_SH)
        env = dict(os.environ, MSOKC_HOME=str(home), MSOKC_RV_EVERY='0.1')
        proc = subprocess.Popen(['bash', str(loop), str(log), str(self.root / 'rv'), 'lab', str(int(time.time()) + 60)],
                                env=env, start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            log.write_text('banner\nMSOKC-HB 3 serving none -\nMSOKC-TUNNEL https://aa-bb-cc.trycloudflare.com %s\n' % RV_TAG)
            self.assertTrue(self.wait_for(lambda: [p.name for p in (self.root / 'rv').iterdir()]))
            time.sleep(1.1)
            other = 'ab' * 16
            with log.open('a') as f:
                f.write('MSOKC-TUNNEL-DOWN\nMSOKC-TUNNEL https://dd-ee-ff.trycloudflare.com %s\n' % other)
            (self.root / 'rv' / ('rv__lab2__1700000000__zz-zz__%s' % RV_TAG)).write_text('')
            self.assertTrue(self.wait_for(lambda: [p.name for p in (self.root / 'rv').iterdir() if 'dd-ee-ff' in p.name]))
            time.sleep(0.3)
            names = sorted(p.name for p in (self.root / 'rv').iterdir())
            self.assertEqual(len(names), 2, names)  # this pod's newest, and the other pod's object untouched
            self.assertTrue(any('__dd-ee-ff__' + other in n for n in names))
            self.assertTrue(any(n.startswith('rv__lab2__') for n in names))
        finally:
            os.killpg(proc.pid, signal.SIGKILL)

    def test_the_reaper_kills_gpu_holders_after_the_deadline(self):
        home = self.root / 'home'
        (home / 'pids').mkdir(parents=True)
        proc = self.root / 'proc'
        for pid, target, cmdline in ((101, '/dev/nvidia0', 'python3\0job.py'), (102, '/dev/null', 'sleep\0'),
                                     (103, '/dev/nvidiactl', 'python3\0queue_runner.py'), (104, '/dev/nvidia3', 'x')):
            (proc / str(pid) / 'fd').mkdir(parents=True)
            (proc / str(pid) / 'fd' / '3').symlink_to(target)
            (proc / str(pid) / 'cmdline').write_bytes(cmdline.encode())
        reaper = self.root / 'reaper.sh'
        reaper.write_text(e2e_pod.REAPER_SH)
        env = dict(os.environ, MSOKC_HOME=str(home), MSOKC_PROC=str(proc), MSOKC_KILL='echo', MSOKC_REAP_EVERY='0.1')
        done = subprocess.run(['timeout', '1.5', 'bash', str(reaper), str(int(time.time()) - 5)], env=env,
                              capture_output=True, text=True)
        self.assertEqual(done.returncode, 124)
        killed = sorted(set(done.stdout.split()) - {'-9'})
        self.assertEqual(killed, ['101', '104'])
        # before the deadline it kills nothing
        done = subprocess.run(['timeout', '1.5', 'bash', str(reaper), str(int(time.time()) + 600)], env=env,
                              capture_output=True, text=True)
        self.assertEqual(done.stdout, '')


class WaitTests(Base):
    def test_ready_wait_with_a_pending_start_that_reports_stopped(self):
        cid = self.fake.add_notebook('msokc-x', status='stopped')
        self.fake.notebooks[cid]['queue'] = ['stopped', 'stopped', 'waiting', 'stopped', 'ready']
        with self.patched():
            details = e2e_pod.wait_ready(cid, 5)
        self.assertEqual(details['status'], 'ready')
        self.assertIn('container %s: waiting' % cid, self.printed.getvalue())

    def test_ready_wait_gives_up(self):
        cid = self.fake.add_notebook('msokc-x', status='stopped')
        with self.patched():
            with self.assertRaisesRegex(RuntimeError, 'not ready within'):
                e2e_pod.wait_ready(cid, 0.1)

    def test_ready_wait_ignores_the_old_plan_after_a_resize(self):
        cid = self.fake.add_notebook('msokc-x', status='ready')
        self.fake.notebooks[cid]['queue'] = ['ready', 'ready']  # the old details read ready with sku 327
        original = self.fake.advance
        calls = []
        def advance(nb):
            original(nb)
            calls.append(1)
            if len(calls) == 3:
                nb['sku_id'] = 330
        self.fake.advance = advance
        with self.patched():
            details = e2e_pod.wait_ready(cid, 5, want_sku=330)
        self.assertEqual(details['sku_details']['specs']['sku_id'], 330)
        self.assertGreaterEqual(len(calls), 3)

    def test_a_dead_status_and_a_vanished_container_stop_the_wait(self):
        cid = self.fake.add_notebook('msokc-x', status='error')
        with self.patched():
            with self.assertRaisesRegex(RuntimeError, 'The container is error'):
                e2e_pod.wait_ready(cid, 5)
            with self.assertRaises(e2e_pod.ContainerGone):
                e2e_pod.wait_ready('999', 5)


class EndTests(Base):
    def test_stop_that_fails_several_times_still_ends_in_a_verified_delete(self):
        cid = self.fake.add_notebook('msokc-x')
        self.fake.stop_errors = 50
        self.fake.ghost_reads = 2
        with self.patched():
            self.assertTrue(e2e_pod.end_container(cid))
        methods = [(m, p) for m, p, _ in self.fake.calls if m != 'GET']
        self.assertEqual(methods.count(('PUT', '/notebooks/%s/actions/' % cid)), e2e_pod.STOP_TRIES)
        self.assertIn(('DELETE', '/notebooks/%s/' % cid), methods)
        self.assertNotIn(cid, {str(n) for n in self.fake.notebooks})
        self.assertIn('delete verified', self.printed.getvalue())

    def test_stop_then_delete_in_that_order(self):
        cid = self.fake.add_notebook('msokc-x')
        with self.patched():
            self.assertTrue(e2e_pod.end_container(cid))
        writes = [(m, p) for m, p, _ in self.fake.calls if m != 'GET']
        self.assertEqual(writes[0], ('PUT', '/notebooks/%s/actions/' % cid))
        self.assertEqual(writes[-1][0], 'DELETE')

    def test_not_verified_while_the_list_still_shows_it(self):
        cid = self.fake.add_notebook('msokc-x')
        self.fake.never_gone = True
        with self.patched():
            self.assertFalse(e2e_pod.end_container(cid))
        self.assertIn('DELETE NOT CONFIRMED', self.printed.getvalue())

    def test_not_verified_when_the_list_cannot_be_read(self):
        cid = self.fake.add_notebook('msokc-x')
        self.fake.list_shape = 'odd'
        with self.patched():
            self.assertFalse(e2e_pod.end_container(cid))

    def test_a_list_in_a_dict_is_read(self):
        cid = self.fake.add_notebook('msokc-x')
        self.fake.list_shape = 'dict'
        with self.patched():
            self.assertTrue(e2e_pod.end_container(cid))

    def test_a_tunnel_that_still_answers_is_not_verified(self):
        cid = self.fake.add_notebook('msokc-x')
        vp.TUNNELS[cid] = 'https://aa-bb.trycloudflare.com'
        with self.patched(), mock.patch.object(bp, 'proxy_get', lambda *a, **k: (True, 200, b'{}')):
            self.assertFalse(e2e_pod.end_container(cid, SECRET))
        self.assertIn('its runner still answers', self.printed.getvalue())

    def test_script_delete_retries_and_reports(self):
        sid = 912
        self.fake.scripts[sid] = dict(name='msokc-x-aa', text='x')
        with self.patched():
            self.assertTrue(e2e_pod.delete_script(dict(script_id=str(sid))))
            self.assertEqual(self.fake.scripts, {})
            self.assertTrue(e2e_pod.delete_script(dict(script_id=str(sid))))  # 404: already gone
            self.fake.read_only = True
            self.fake.scripts[sid] = dict(name='x', text='y')
            self.assertFalse(e2e_pod.delete_script(dict(script_id=str(sid), script_name='msokc-x-aa', hf_token=True)))
        self.assertIn('NOT DELETED', self.printed.getvalue())
        self.assertIn('weights token', self.printed.getvalue())


class StartTests(Base):
    def test_start_jobs_stop(self):
        with self.patched(extra_env={'HF_TOKEN': HF_TOKEN}):
            thread = self.agent(jobs=[DONE_JOB])
            code = self.start('--require-hf-token', '--balance', '60', '--max-cost', '1')
            thread.join(10)
        text = self.all_text()
        self.assertEqual(code, 0, text)
        # the create body is the console's, with the plan's ids and the registered key
        body = self.fake.bodies[0]
        self.assertEqual(body, e2e_pod.create_body('msokc-lab', 200, 77, e2e_pod.IMAGE, 1, 327, 3828, PUBKEY, 55, 912))
        # the script holds the env and the token, and is gone at the end
        self.assertEqual(self.fake.scripts, {})
        self.assertIn('deleted start script 912', text)
        self.assertIn('it held the weights token', text)
        self.assertEqual(self.fake.notebooks, {})
        self.assertFalse(qp.pod_file('lab').exists())
        self.assertEqual(job_record.ids('e2e'), [])
        self.assertTrue(self.guard.terminated)
        log = (self.records() / 'queue.log').read_text().splitlines()
        self.assertIn('| j0001 | lane-1 | done | 0 |', log[2])
        spend = (self.records() / 'spend.md').read_text().strip()
        self.assertRegex(spend, r'^\| \d\d:\d\d-\d\d:\d\d \| e2e 30301 \| 1× H200 SXM spot, \$1\.00/h \(E2E, Chennai\) \| '
                                r'[0-9.]+ \| about \$0\.\d\d \| queue pod lab \| 1 jobs; stopped by the operator; '
                                r'delete verified \|$')
        self.assertIn('plan: 1 x H200 Spot at $1.00 an hour', text)
        # the weights token and the keys never appear in what the tool printed or wrote
        for value in (HF_TOKEN, API_KEY, AUTH_TOKEN):
            self.assertNotIn(value, text)
        self.assertEqual(self.fake.keys[0]['ssh_key'], PUBKEY)
        self.assertEqual([c for c in self.fake.writes() if c[1] == '/ssh_keys/'], [])  # already registered
        self.assertEqual([c for c in self.fake.writes() if c[1] == '/datasets/'], [])  # reused

    def test_pod_json_is_what_pod_queue_reads(self):
        seen = {}

        def agent():
            for _ in range(500):
                if qp.pod_file('lab').exists():
                    break
                time.sleep(0.02)
            seen['pod'] = pod_queue.load('lab')
            seen['record'] = job_record.read('e2e', '30301')
            e2e_pod.STOPPING.append(1)
        thread = threading.Thread(target=agent, daemon=True)
        thread.start()
        with self.patched():
            code = self.start()
            thread.join(10)
        self.assertEqual(code, 0, self.all_text())
        pod = seen['pod']
        self.assertEqual((pod['instance_id'], pod['count'], pod['name']), ('30301', 1, 'lab'))
        self.assertEqual(pod['url'], 'https://phase-1-gpus-1.trycloudflare.com')
        self.assertTrue(pod['deadline_epoch'] > time.time())
        self.assertLess(pod['job_deadline_epoch'], pod['deadline_epoch'])
        rec = seen['record']
        self.assertEqual((rec['provider'], rec['queue'], rec['stage'], rec['script_id']), ('e2e', 'lab', 'running', '912'))
        self.assertEqual(rec['secret'], pod['secret'])

    def test_the_deadline_ends_the_pod(self):
        with self.patched():
            code = self.start(minutes='0.06')
        self.assertEqual(code, 0, self.all_text())
        self.assertIn('closing the queue: deadline', self.printed.getvalue())
        self.assertIn('delete verified', (self.records() / 'spend.md').read_text())
        self.assertEqual(self.fake.notebooks, {})

    def test_via_resize_stops_resizes_and_never_starts(self):
        with self.patched():
            thread = self.agent()
            code = self.start('--via-resize', '--disk-gb', '900', gpus='8')
            thread.join(10)
        text = self.all_text()
        self.assertEqual(code, 0, text)
        first = self.fake.bodies[0]
        self.assertEqual((first['sku_id'], first['sku_item_price_id'], first['disk_size_in_gb']), (327, 3828, 900))
        writes = [(m, p) for m, p, _ in self.fake.writes()]
        stop = ('PUT', '/notebooks/30301/actions/')
        resize = ('PUT', '/notebooks/30301/')
        self.assertLess(writes.index(stop), writes.index(resize))
        starts = [c for c in self.fake.calls if c[0] == 'PUT' and c[1].endswith('/actions/') and 'Start' in str(c)]
        self.assertEqual(starts, [])
        body = [b for m, p, b in self.fake.writes() if (m, p) == resize][0]
        self.assertEqual(body, {'cluster_type': 'tir-cluster', 'sku_id': 330, 'sku_item_price_id': 3834})
        # the second address (8 GPUs) was the one used, not the stale first one
        self.assertEqual(vp.TUNNELS['30301'], 'https://phase-2-gpus-8.trycloudflare.com')
        self.assertIn('8 GPUs', text)
        self.assertIn('topology: 8 GPUs, every pair NVLink: True', text)
        self.assertRegex((self.records() / 'spend.md').read_text(), r'8× H200 SXM spot, \$8\.10/h')
        summary = json.loads(next(self.records().rglob('summary.json')).read_text())
        self.assertEqual([p[1] for p in summary['phases']], [1.0, 8.0])
        self.assertEqual(self.fake.scripts, {})

    def test_direct_eight_gpu_create(self):
        with self.patched():
            thread = self.agent()
            code = self.start('--disk-gb', '900', gpus='8')
            thread.join(10)
        self.assertEqual(code, 0, self.all_text())
        body = self.fake.bodies[0]
        self.assertEqual((body['sku_id'], body['sku_item_price_id'], body['disk_size_in_gb']), (330, 3834, 900))
        self.assertEqual([m for m, p, b in self.fake.writes() if p == '/notebooks/30301/' and m == 'PUT'], [])

    def test_a_non_spot_answer_deletes_the_container_at_once(self):
        self.fake.spot = False
        with self.patched():
            code = self.start()
        text = self.all_text()
        self.assertEqual(code, 1, text)
        self.assertIn('The container does not match the request: the container is not Spot', text)
        self.assertEqual(self.fake.notebooks, {})
        self.assertEqual(self.fake.scripts, {})
        self.assertFalse(qp.pod_file('lab').exists())
        self.assertEqual(job_record.ids('e2e'), [])
        self.assertIn('delete verified', text)

    def test_a_wrong_price_deletes_the_container(self):
        self.fake.price = 5.29
        with self.patched():
            code = self.start()
        self.assertEqual(code, 1, self.all_text())
        self.assertIn('costs $5.29 an hour, not $1.00', self.all_text().replace('plan costs', 'costs'))
        self.assertEqual(self.fake.notebooks, {})

    def test_a_wrong_image_deletes_the_container(self):
        self.fake.image = 'lmsysorg/sglang:other'
        with self.patched():
            code = self.start()
        self.assertEqual(code, 1, self.all_text())
        self.assertIn('the image is not the one asked for', self.all_text())
        self.assertEqual(self.fake.notebooks, {})

    def test_a_read_only_token_prints_one_clear_line(self):
        self.fake.read_only = True
        self.fake.keys = []  # the first write is the key
        with self.patched():
            code = self.start()
        self.assertEqual(code, 2)
        lines = [l for l in self.printed.getvalue().splitlines() if l.strip()]
        self.assertEqual(len(lines), 2, lines)  # the plan line is not printed yet; one for the missing balance, one refusal
        self.assertIn('The E2E token is read-only: POST /ssh_keys/ returned HTTP 403 (a required role is missing)', lines[-1])
        self.assertEqual(self.fake.notebooks, {})
        self.assertEqual(self.fake.scripts, {})

    def test_a_read_only_token_with_everything_registered_stops_at_the_script(self):
        self.fake.read_only = True
        with self.patched():
            code = self.start()
        self.assertEqual(code, 2)
        self.assertIn('POST /notebooks/init-script/ returned HTTP 403', self.printed.getvalue())
        self.assertEqual(self.fake.notebooks, {})

    def test_the_key_and_the_dataset_are_made_when_missing(self):
        self.fake.keys, self.fake.datasets = [], []
        with self.patched():
            thread = self.agent()
            code = self.start()
            thread.join(10)
        self.assertEqual(code, 0, self.all_text())
        posted = [(p, b) for m, p, b in self.fake.writes() if m == 'POST' and p in ('/ssh_keys/', '/datasets/')]
        self.assertEqual([p for p, b in posted], ['/ssh_keys/', '/datasets/'])
        self.assertEqual(posted[0][1]['ssh_key'], PUBKEY)
        self.assertEqual(posted[1][1], {'name': 'msokc-rv', 'storage_type': 'managed'})
        self.assertEqual(self.fake.bodies[0]['dataset_id_list'], [])  # made for its bucket keys; not mounted (Nov 15)

    def test_the_image_app_list_may_be_a_dict(self):
        self.fake.apps = {'base_os': {'id': 4, 'is_ssh_required': True}, 'other': {'id': 2}}
        with self.patched():
            thread = self.agent()
            self.assertEqual(self.start(), 0, self.all_text())
            thread.join(10)
        self.assertEqual(self.fake.bodies[0]['app_id'], 4)

    def test_an_existing_msokc_container_refuses(self):
        self.fake.add_notebook('msokc-old', status='stopped')
        self.fake.add_notebook('someone-elses')
        with self.patched():
            code = self.start()
        self.assertEqual(code, 2)
        self.assertIn('id 30301, msokc-old, stopped', self.printed.getvalue())
        self.assertNotIn('someone-elses', self.printed.getvalue())
        self.assertEqual(self.fake.writes(), [])

    def test_the_price_and_budget_refusals_create_nothing(self):
        cases = [(('--max-rate', '0.5'), 'not within --max-rate'), (('--max-cost', '0.01'), 'above --max-cost'),
                 (('--balance', '4.05'), 'under the \\$4.00 floor|floor')]
        for extra, word in cases:
            with self.subTest(extra):
                self.printed.truncate(0)
                self.printed.seek(0)
                with self.patched():
                    self.assertEqual(self.start(*extra), 2)
                self.assertRegex(self.printed.getvalue(), word)
                self.assertEqual(self.fake.writes(), [])
        with self.patched():
            self.fake.catalog = catalog(g1=dict(is_inventory_available=False))
            self.assertEqual(self.start(), 2)
            self.assertIn('out of stock', self.printed.getvalue())
        with self.patched():
            self.assertEqual(self.start('--via-resize'), 2)  # one GPU cannot resize
            self.assertEqual(self.start(minutes='5000'), 2)
            self.assertEqual(self.start(name='Bad_Name'), 2)
            self.assertEqual(self.start('--require-hf-token'), 2)  # no HF_TOKEN in the environment
        self.assertEqual(self.fake.writes(), [])

    def test_dry_run_changes_nothing_and_prints_the_plan(self):
        self.fake.keys, self.fake.datasets = [], []
        with self.patched(extra_env={'HF_TOKEN': HF_TOKEN}):
            code = self.start('--dry-run', '--require-hf-token', '--via-resize', gpus='8')
        self.assertEqual(code, 0)
        self.assertEqual(self.fake.writes(), [])
        text = self.printed.getvalue()
        plan = json.loads(text[text.index('{'):])
        self.assertTrue(plan['dry_run'])
        self.assertEqual(plan['create_body']['public_key'], ['<public key>'])
        self.assertEqual(plan['create_body']['sku_id'], 327)
        self.assertEqual(plan['sku_id'], 330)
        self.assertNotIn(HF_TOKEN, text)
        self.assertNotIn(PUBKEY, text)

    def test_an_unclear_create_deletes_what_exists(self):
        self.fake.create_mode = 'unclear_exists'
        with self.patched():
            code = self.start()
        self.assertEqual(code, 1, self.all_text())
        self.assertEqual(self.fake.notebooks, {})
        self.assertEqual(self.fake.scripts, {})
        self.assertIn('the create call failed', self.printed.getvalue())

    def test_a_refused_create_shows_the_provider_text_and_removes_the_script(self):
        self.fake.create_mode = 'error_none'
        with self.patched():
            code = self.start()
        self.assertEqual(code, 4, self.all_text())
        self.assertIn('E2E created no container: E2E HTTP 400 on POST /notebooks/: {"e2e_registry_image_url": "not an image"}',
                      self.printed.getvalue())
        self.assertEqual(self.fake.scripts, {})
        self.assertEqual(job_record.ids('e2e'), [])

    def test_a_container_that_never_gets_ready_ends_in_a_verified_delete(self):
        self.fake.ready_queue = ['waiting'] * 100000
        with self.patched():
            code = self.start()
        self.assertEqual(code, 1, self.all_text())
        self.assertIn('was not ready within', self.printed.getvalue())
        self.assertEqual(self.fake.notebooks, {})
        self.assertEqual(self.fake.scripts, {})

    def test_the_tunnel_never_appears(self):
        self.fake.publish = lambda nb: None
        with self.patched():
            code = self.start()
        self.assertEqual(code, 1, self.all_text())
        self.assertIn('The runner did not answer within', self.printed.getvalue())
        self.assertEqual(self.fake.notebooks, {})

    def test_a_stop_request_before_the_queue_opens_ends_the_pod(self):
        self.fake.ready_queue = ['waiting'] * 100000
        def agent():
            for _ in range(500):
                if self.fake.notebooks:
                    break
                time.sleep(0.01)
            e2e_pod.STOPPING.append(1)
        threading.Thread(target=agent, daemon=True).start()
        with self.patched(), mock.patch.object(e2e_pod, 'READY_LIMIT', 30):
            code = self.start()
        self.assertEqual(code, 1, self.all_text())
        self.assertIn('stopped by the operator before the queue opened', self.printed.getvalue())
        self.assertEqual(self.fake.notebooks, {})

    def test_a_reclaimed_spot_node_ends_the_pod(self):
        self.fake.reclaim_after = 2
        with self.patched():
            code = self.start()
        self.assertEqual(code, 1, self.all_text())
        self.assertIn('the container left ready (stopped)', self.printed.getvalue())
        self.assertEqual(self.fake.notebooks, {})
        self.assertIn('the container left ready', (self.records() / 'spend.md').read_text())

    def test_a_pod_left_by_a_dead_controller_is_refused(self):
        with self.patched():
            qp.write_pod('lab', dict(controller_pid=999999999))
            self.assertEqual(self.start(), 2)
        self.assertIn('controller is gone', self.printed.getvalue())

    def test_failed_delete_returns_3_and_keeps_the_guard(self):
        self.fake.never_gone = True
        with self.patched():
            thread = self.agent()
            code = self.start()
            thread.join(10)
        self.assertEqual(code, 3, self.all_text())
        self.assertFalse(self.guard.terminated)
        self.assertIn('DELETE NOT VERIFIED', self.printed.getvalue())
        self.assertEqual(len(job_record.ids('e2e')), 1)  # kept for `stop` and `sweep`
        self.assertEqual(len(self.fake.scripts), 1)


class ControlTests(Base):
    def make_pod(self, deadline=None, stage='running', url='https://phase-1-gpus-1.trycloudflare.com', name='lab'):
        cid = self.fake.add_notebook('msokc-lab')
        self.fake.scripts[912] = dict(name='msokc-lab-aa', text='x')
        now = time.time()
        rec = dict(provider='e2e', id=cid, label='msokc-queue-lab-x', secret=SECRET, out=str(self.records()),
                   deadline_epoch=deadline or now + 600, gpu='h200', count=1, rate_per_hour=1.0, once=0.0,
                   created_epoch=now - 120, purpose='queue pod lab', spend_file=None, uploads_sent=True,
                   allow_no_nvlink=False, kind='spot', where='E2E Chennai', minutes=10, credit_before=None,
                   queue=name, margin_s=60, container_name='msokc-lab', script_id='912', script_name='msokc-lab-aa',
                   dataset_id=77, disk_gb=200, disk_per_hour=0.0, via_resize=False, image=e2e_pod.IMAGE,
                   hf_token=False, stage=stage, phases=[[now - 120, 1.0]])
        job_record.write(rec)
        pod = dict(name=name, label=rec['label'], instance_id=cid, url=url, secret=SECRET,
                   deadline_epoch=rec['deadline_epoch'], job_deadline_epoch=rec['deadline_epoch'] - 60,
                   controller_pid=999999999, gpu='H200', count=1, rate_per_hour=1.0, created_epoch=now - 120,
                   where='E2E Chennai', kind='spot', once=0.0)
        if stage == 'running':
            qp.write_pod(name, pod)
        vp.TUNNELS.pop(cid, None)
        (self.records() / rec['label']).mkdir(parents=True, exist_ok=True)
        return cid, rec

    def test_stop_without_a_controller_deletes_here(self):
        with self.patched():
            cid, rec = self.make_pod()
            self.fake.jobs = [DONE_JOB]
            code = e2e_pod.main(['stop', '--name', 'lab'])
        self.assertEqual(code, 0, self.all_text())
        self.assertEqual(self.fake.notebooks, {})
        self.assertEqual(self.fake.scripts, {})
        self.assertFalse(qp.pod_file('lab').exists())
        self.assertEqual(job_record.ids('e2e'), [])
        self.assertIn('stopped by the operator; delete verified', (self.records() / 'spend.md').read_text())
        self.assertIn('| j0001 | lane-1 | done | 0 |', (self.records() / 'queue.log').read_text())

    def test_stop_with_a_live_controller_sends_sigterm(self):
        with self.patched():
            cid, rec = self.make_pod()
            pod = json.loads(qp.pod_file('lab').read_text())
            pod['controller_pid'] = os.getpid()
            qp.write_pod('lab', pod)
            sent = []

            def kill(pid, sig):  # the controller ends the pod and removes its files
                sent.append((pid, sig))
                qp.pod_file('lab').unlink()
                job_record.remove('e2e', cid)
            alive = iter([True, True, False, False, False])
            with mock.patch.object(e2e_pod, 'controller_alive', lambda p: next(alive)), \
                    mock.patch.object(os, 'kill', kill), mock.patch.object(time, 'sleep', lambda s: None):
                code = e2e_pod.main(['stop', '--name', 'lab'])
        self.assertEqual(sent, [(os.getpid(), signal.SIGTERM)])
        self.assertEqual(code, 0)

    def test_stop_without_a_record_is_refused(self):
        with self.patched():
            self.assertEqual(e2e_pod.main(['stop', '--name', 'nope']), 2)
        self.assertIn('No E2E queue pod named nope', self.printed.getvalue())

    def test_adopt_takes_the_guard_and_ends_at_the_deadline(self):
        with self.patched():
            cid, rec = self.make_pod(deadline=time.time() + 0.5)
            self.fake.jobs = [DONE_JOB]
            code = e2e_pod.main(['adopt', '--name', 'lab'])
        text = self.all_text()
        self.assertEqual(code, 0, text)
        self.assertIn('adopted container %s; guard' % cid, text)
        self.assertIn('closing the queue: deadline', text)
        self.assertEqual(self.fake.notebooks, {})
        self.assertEqual(self.fake.scripts, {})
        self.assertIn('1 jobs; deadline; delete verified', (self.records() / 'spend.md').read_text())
        self.assertTrue(self.guard.terminated)
        self.assertFalse(qp.pod_file('lab').exists())

    def test_adopt_stops_on_request(self):
        with self.patched():
            cid, rec = self.make_pod()
            threading.Timer(0.3, lambda: e2e_pod.STOPPING.append(1)).start()
            code = e2e_pod.main(['adopt', '--name', 'lab'])
        self.assertEqual(code, 0, self.all_text())
        self.assertEqual(self.fake.notebooks, {})

    def test_adopt_follows_a_moved_tunnel(self):
        with self.patched():
            cid, rec = self.make_pod(url='https://old-old-old.trycloudflare.com')
            nb = self.fake.notebooks[cid]
            self.fake.publish(nb)  # the loop on the pod wrote the address it has now
            threading.Timer(0.3, lambda: e2e_pod.STOPPING.append(1)).start()
            code = e2e_pod.main(['adopt', '--name', 'lab'])
        self.assertEqual(code, 0, self.all_text())
        self.assertEqual(vp.TUNNELS[cid], 'https://phase-1-gpus-1.trycloudflare.com')

    def test_adopt_of_a_container_already_gone(self):
        with self.patched():
            cid, rec = self.make_pod()
            del self.fake.notebooks[cid]
            code = e2e_pod.main(['adopt', '--name', 'lab'])
        self.assertEqual(code, 1)
        self.assertIn('is already gone', self.printed.getvalue())
        self.assertEqual(self.fake.scripts, {})
        self.assertEqual(job_record.ids('e2e'), [])
        self.assertFalse(qp.pod_file('lab').exists())

    def test_adopt_of_a_pod_that_never_opened_ends_it(self):
        with self.patched():
            cid, rec = self.make_pod(stage='resizing')
            code = e2e_pod.main(['adopt', '--name', 'lab'])
        self.assertEqual(code, 1, self.all_text())
        self.assertIn('never opened its queue', self.printed.getvalue())
        self.assertEqual(self.fake.notebooks, {})

    def test_adopt_is_refused_while_a_controller_lives(self):
        with self.patched():
            self.make_pod()
            with mock.patch.object(e2e_pod, 'controller_alive', lambda p: True):
                self.assertEqual(e2e_pod.main(['adopt', '--name', 'lab']), 2)
        self.assertIn('has a controller', self.printed.getvalue())

    def test_status_hides_the_secret(self):
        with self.patched():
            self.make_pod()
            code = e2e_pod.main(['status', '--name', 'lab'])
        self.assertEqual(code, 0)
        text = self.printed.getvalue()
        self.assertNotIn(SECRET, text)
        self.assertIn('"controller_alive": false', text)
        self.assertIn('"status": "ready"', text)
        self.assertNotIn('someone@example.com', text)

    def test_guard_ends_a_pod_whose_controller_died(self):
        with self.patched():
            cid, rec = self.make_pod(deadline=time.time() - 10)
            evidence = self.root / 'guard.json'
            slept = []
            args = type('A', (), dict(name='lab', deadline_epoch=str(time.time() - 10), evidence=str(evidence)))()
            counter = iter(range(0, 100000, 100))
            code = e2e_pod.cmd_guard(args, sleep=lambda s: slept.append(s), mono=lambda: next(counter))
        self.assertEqual(code, 1, self.all_text())
        self.assertEqual(self.fake.notebooks, {})
        self.assertEqual(json.loads(evidence.read_text())['state'], 'ended')
        self.assertIn('the guard ended the pod after its deadline', (self.records() / 'spend.md').read_text())

    # keep the disk ("park"): the container is stopped at its end, not deleted (the user, Nov 15)

    def test_a_marked_pod_is_stopped_and_kept_at_the_deadline(self):
        with self.patched():
            cid, rec = self.make_pod(deadline=time.time() + 0.5)
            self.fake.jobs = [DONE_JOB]
            self.assertEqual(e2e_pod.main(['park', '--name', 'lab']), 0)
            code = e2e_pod.main(['adopt', '--name', 'lab'])
        text = self.all_text()
        self.assertEqual(code, 0, text)
        self.assertEqual(self.fake.notebooks[cid]['status'], 'stopped')
        self.assertNotIn(('DELETE', '/notebooks/%s/' % cid), [(m, p) for m, p, b in self.fake.writes()])
        self.assertIn(912, self.fake.scripts)  # the start script stays: a resume rewrites it
        self.assertFalse(qp.pod_file('lab').exists())
        kept = job_record.read('e2e', cid)
        self.assertEqual(kept['stage'], 'parked')
        self.assertEqual(kept['phases'][-1][1], 0.0)  # no GPU rate from the stop on
        self.assertIn('1 jobs; deadline; PARKED: stopped, disk kept', (self.records() / 'spend.md').read_text())
        self.assertTrue(self.guard.terminated)

    def test_a_park_that_cannot_be_confirmed_never_deletes_a_marked_pod(self):
        # Nov 17: a marked pod holds the kept disk (the weights). E2E answers 502 now and then; an unconfirmed park
        # must leave the container for a park by hand, never delete it.
        with self.patched(), mock.patch.object(e2e_pod, 'stop_and_wait', side_effect=RuntimeError('did not stop')):
            cid, rec = self.make_pod(deadline=time.time() + 0.5)
            self.assertEqual(e2e_pod.main(['park', '--name', 'lab']), 0)
            code = e2e_pod.main(['adopt', '--name', 'lab'])
        self.assertEqual(code, 3, self.all_text())
        self.assertIn(cid, self.fake.notebooks)
        self.assertEqual(job_record.ids('e2e'), [rec['id']])
        self.assertIn('PARK NOT CONFIRMED', self.all_text())
        self.assertIn('NOT deleting', self.all_text())
        self.assertNotIn('DELETE', [w[0] for w in self.fake.writes()])

    def test_a_park_is_confirmed_after_failed_status_reads(self):
        original = e2e_pod.stop_and_wait
        failed = []

        def flaky(cid):
            if len(failed) < 3:
                failed.append(1)
                raise RuntimeError('E2E HTTP 502')
            return original(cid)
        with self.patched(), mock.patch.object(e2e_pod, 'stop_and_wait', side_effect=flaky):
            cid, rec = self.make_pod(deadline=time.time() + 0.5)
            self.assertEqual(e2e_pod.main(['park', '--name', 'lab']), 0)
            code = e2e_pod.main(['adopt', '--name', 'lab'])
        self.assertEqual(code, 0, self.all_text())
        self.assertEqual(self.fake.notebooks[cid]['status'], 'stopped')
        self.assertIn('PARKED', (self.records() / 'spend.md').read_text())

    def test_park_off_deletes_as_before(self):
        with self.patched():
            cid, rec = self.make_pod(deadline=time.time() + 0.5)
            e2e_pod.main(['park', '--name', 'lab'])
            e2e_pod.main(['park', '--name', 'lab', '--off'])
            code = e2e_pod.main(['adopt', '--name', 'lab'])
        self.assertEqual(code, 0, self.all_text())
        self.assertEqual(self.fake.notebooks, {})

    def test_the_guard_leaves_a_parked_pod_and_parks_a_marked_one(self):
        with self.patched():
            cid, rec = self.make_pod(deadline=time.time() - 10, stage='parked')
            self.fake.notebooks[cid]['status'] = 'stopped'
            evidence = self.root / 'guard.json'
            args = type('A', (), dict(name='lab', deadline_epoch=str(time.time() - 10), evidence=str(evidence)))()
            counter = iter(range(0, 100000, 100))
            code = e2e_pod.cmd_guard(args, sleep=lambda s: None, mono=lambda: next(counter))
            self.assertEqual(code, 0, self.all_text())
            self.assertEqual(self.fake.writes(), [])
            self.assertIn('parked', json.loads(evidence.read_text())['note'])
            job_record.remove('e2e', cid)
            del self.fake.notebooks[cid]
            cid2, rec2 = self.make_pod(deadline=time.time() - 10)
            job_record.write(dict(rec2, park=True))
            counter = iter(range(0, 100000, 100))
            code = e2e_pod.cmd_guard(args, sleep=lambda s: None, mono=lambda: next(counter))
        self.assertEqual(self.fake.notebooks[cid2]['status'], 'stopped', self.all_text())
        self.assertEqual(job_record.read('e2e', cid2)['stage'], 'parked')

    def test_adopt_refuses_a_parked_pod_and_only_the_flag_deletes_it(self):
        with self.patched():
            cid, rec = self.make_pod(stage='parked')
            self.fake.notebooks[cid]['status'] = 'stopped'
            self.assertEqual(e2e_pod.main(['adopt', '--name', 'lab']), 2)
            self.assertIn(cid, self.fake.notebooks)
            # a plain stop keeps a parked pod and its disk
            self.assertEqual(e2e_pod.main(['stop', '--name', 'lab']), 0, self.all_text())
            self.assertIn(cid, self.fake.notebooks)
            self.assertEqual(job_record.ids('e2e'), [rec['id']])
            code = e2e_pod.main(['stop', '--name', 'lab', '--delete-kept-disk'])
        self.assertEqual(code, 0, self.all_text())
        self.assertEqual(self.fake.notebooks, {})
        self.assertEqual(job_record.ids('e2e'), [])

    def test_guard_does_nothing_when_the_controller_finished(self):
        with self.patched():
            evidence = self.root / 'guard.json'
            args = type('A', (), dict(name='lab', deadline_epoch=str(time.time() - 10), evidence=str(evidence)))()
            counter = iter(range(0, 100000, 100))
            code = e2e_pod.cmd_guard(args, sleep=lambda s: None, mono=lambda: next(counter))
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(evidence.read_text())['state'], 'done')
        self.assertEqual(self.fake.writes(), [])


class ResumeTests(Base):
    """`resume`: a parked container (stopped, disk kept) starts again for a new end time."""

    make_pod = ControlTests.make_pod

    def parked(self, count=1, **changes):
        cid, rec = self.make_pod(stage='parked')
        nb = self.fake.notebooks[cid]
        nb['status'] = 'stopped'
        now = time.time()
        rec = dict(rec, count=count, disk_gb=900, disk_per_hour=70 / 720, park=True, parked_epoch=now - 3600,
                   phases=[[now - 7200, 1.0], [now - 3600, 0.0]], deadline_epoch=now - 3600 + 60, **changes)
        job_record.write(rec)
        return cid, job_record.read('e2e', cid)

    def resume(self, *extra, gpus='1', minutes='0.1', cost='5', balance='100'):
        return e2e_pod.main(['resume', '--name', 'lab', '--gpus', gpus, '--minutes', minutes, '--max-cost', cost,
                             '--balance', balance, *extra])

    def unchanged(self, cid, rec):
        self.assertEqual(self.fake.writes(), [])
        self.assertEqual(job_record.read('e2e', cid), rec)
        self.assertEqual(self.fake.notebooks[cid]['status'], 'stopped')

    def test_resume_at_the_same_plan_starts_and_parks_again(self):
        guarded = []

        def arm(name, deadline, records):
            guarded.append(deadline)
            return self.guard
        with self.patched(), mock.patch.object(e2e_pod, 'arm_guard', arm), \
                mock.patch.object(qp, 'write_pod', wraps=qp.write_pod) as wrote:
            cid, rec = self.parked()
            before = time.time()
            code = self.resume()
            kept = job_record.read('e2e', cid)
        text = self.all_text()
        self.assertEqual(code, 0, text)
        call = [(m, p) for m, p, b in self.fake.writes()]
        self.assertEqual(self.fake.actions, ['action=Start', 'action=Stop'])
        self.assertNotIn(('PUT', '/notebooks/%s/' % cid), call)
        script = self.fake.scripts[912]['text']
        deadline = int(re.search(r'export MSOKC_DEADLINE=(\d+)', script).group(1))
        self.assertAlmostEqual(deadline, before + 6, delta=5)
        self.assertEqual(len(guarded), 1)
        self.assertAlmostEqual(guarded[0], deadline, delta=1)
        pod = wrote.call_args_list[0][0][1]
        self.assertEqual((pod['count'], pod['rate_per_hour'], pod['deadline_epoch']), (1, 1.0, guarded[0]))
        self.assertEqual(pod['url'], 'https://phase-1-gpus-1.trycloudflare.com')
        self.assertIn('queue lab is open', text)
        self.assertEqual(self.fake.notebooks[cid]['status'], 'stopped')
        self.assertEqual(kept['stage'], 'parked')
        self.assertTrue(kept['park'])
        self.assertEqual(kept['phases'][-1][1], 0.0)
        self.assertEqual([p[1] for p in kept['phases']], [1.0, 0.0, 1.0, 0.0])
        self.assertAlmostEqual(kept['deadline_epoch'], guarded[0], delta=1)
        self.assertEqual((kept['minutes'], kept['margin_s'], kept['count']), (0.1, 60, 1))
        self.assertGreaterEqual(kept['spend_from_epoch'], before)
        self.assertFalse(qp.pod_file('lab').exists())
        self.assertIn(912, self.fake.scripts)
        self.assertNotIn('HF_TOKEN', script)

    def test_the_record_says_running_with_the_new_deadline_before_the_start(self):
        seen = []
        original = e2e_pod.start_container

        def start(cid):
            seen.append(job_record.read('e2e', cid))
            return original(cid)
        with self.patched(), mock.patch.object(e2e_pod, 'start_container', start):
            cid, rec = self.parked()
            self.resume()
        self.assertEqual(seen[0]['stage'], 'running')
        self.assertGreater(seen[0]['deadline_epoch'], time.time() - 1)
        self.assertEqual(seen[0]['phases'][-1][1], 1.0)
        self.assertEqual(len(seen[0]['phases']), 3)
        self.assertTrue(seen[0]['park'])

    def test_resume_at_another_gpu_count_resizes_and_does_not_start(self):
        with self.patched():
            cid, rec = self.parked()
            code = self.resume(gpus='8', cost='5', balance='100')
        self.assertEqual(code, 0, self.all_text())
        writes = self.fake.writes()
        puts = [b for m, p, b in writes if (m, p) == ('PUT', '/notebooks/%s/' % cid)]
        self.assertEqual(puts, [{'cluster_type': 'tir-cluster', 'sku_id': 330, 'sku_item_price_id': 3834}])
        self.assertEqual(self.fake.actions, ['action=Stop'])  # the end's park only: no Start
        kept = job_record.read('e2e', cid)
        self.assertEqual((kept['stage'], kept['count']), ('parked', 8))
        self.assertEqual([p[1] for p in kept['phases']], [1.0, 0.0, 8.0, 0.0])

    def test_the_gpu_count_one_after_a_larger_target_marks_the_stage(self):
        seen = []
        original = e2e_pod.start_container

        def start(cid):
            seen.append(job_record.read('e2e', cid))
            return original(cid)
        with self.patched(), mock.patch.object(e2e_pod, 'start_container', start):
            cid, rec = self.parked(count=8)
            self.assertEqual(self.resume(), 0, self.all_text())
        self.assertTrue(seen[0]['stage_first'])
        self.assertEqual(seen[0]['count'], 1)

    def test_refusals_change_nothing(self):
        with self.patched():
            cid, rec = self.parked()
            cases = {
                'over the max cost': dict(cost='0.1', minutes='30'),
                'balance under the floor': dict(balance='4.05', minutes='30'),
                'minutes too long': dict(minutes='241'),
                'minutes too short': dict(minutes='0.01'),
            }
            for word, kw in cases.items():
                with self.subTest(word):
                    self.assertEqual(self.resume(**kw), 2, self.printed.getvalue())
                    self.unchanged(cid, rec)
            with self.subTest('bad name'):
                self.assertEqual(e2e_pod.main(['resume', '--name', 'Bad_Name', '--gpus', '1', '--minutes', '5',
                                               '--max-cost', '5', '--balance', '100']), 2)
            with self.subTest('controller alive'):
                qp.write_pod('lab', dict(controller_pid=os.getpid()))
                with mock.patch.object(e2e_pod, 'controller_alive', lambda p: True):
                    self.assertEqual(self.resume(), 2)
                self.unchanged(cid, rec)
                qp.pod_file('lab').unlink()
            with self.subTest('container not stopped'):
                self.fake.notebooks[cid]['status'] = 'ready'
                self.assertEqual(self.resume(), 2)
                self.assertEqual(self.fake.writes(), [])
                self.assertEqual(job_record.read('e2e', cid), rec)
                self.fake.notebooks[cid]['status'] = 'stopped'
            with self.subTest('not parked'):
                job_record.write(dict(rec, stage='running'))
                self.assertEqual(self.resume(), 2)
                self.assertEqual(self.fake.writes(), [])
                self.assertEqual(job_record.read('e2e', cid)['stage'], 'running')
        text = self.printed.getvalue()
        for word in ('above --max-cost', 'under the $4.00 floor', '--minutes must be between', 'is not parked',
                     'not list container', 'has a controller'):
            self.assertIn(word, text)

    def test_a_balance_that_leaves_less_than_the_floor_is_refused(self):
        with self.patched():
            cid, rec = self.parked()
            self.assertEqual(self.resume(gpus='8', minutes='120', cost='50', balance='15'), 2)
            self.unchanged(cid, rec)
        self.assertIn('Top up', self.printed.getvalue())

    def test_dry_run_changes_nothing(self):
        with self.patched():
            cid, rec = self.parked()
            code = self.resume('--dry-run', gpus='8', minutes='30')
            self.unchanged(cid, rec)
        self.assertEqual(code, 0)
        self.assertEqual(self.fake.scripts[912]['text'], 'x')
        out = self.printed.getvalue()
        self.assertIn('"rate_per_hour": 8.0', out)
        self.assertIn('"planned_cost"', out)
        self.assertIn('"deadline_utc"', out)
        self.assertNotIn(SECRET, out)

    def test_the_hf_token_goes_in_only_when_asked_and_is_never_printed(self):
        with self.patched(extra_env={'HF_TOKEN': HF_TOKEN}):
            cid, rec = self.parked()
            self.assertEqual(self.resume(), 0)
            self.assertNotIn('HF_TOKEN', self.fake.scripts[912]['text'])
            job_record.write(dict(job_record.read('e2e', cid), stage='parked'))
            self.fake.notebooks[cid]['status'] = 'stopped'
            self.assertEqual(self.resume('--require-hf-token'), 0, self.all_text())
        self.assertIn(HF_TOKEN, self.fake.scripts[912]['text'])
        self.assertNotIn(HF_TOKEN, self.all_text())
        self.assertTrue(job_record.read('e2e', cid)['hf_token'])

    def test_a_failure_after_the_start_ends_parked_and_says_so(self):
        with self.patched(), mock.patch.object(self.fake, 'publish', lambda nb: None):
            cid, rec = self.parked()
            code = self.resume(minutes='5')
        text = self.all_text()
        self.assertEqual(code, 1, text)
        self.assertIn('The runner did not answer', text)
        self.assertIn('parked: container', text)
        self.assertEqual(self.fake.notebooks[cid]['status'], 'stopped')
        kept = job_record.read('e2e', cid)
        self.assertEqual((kept['stage'], kept['park']), ('parked', True))
        self.assertEqual(kept['phases'][-1][1], 0.0)
        self.assertIn('PARKED', (self.records() / 'spend.md').read_text())

    def test_a_failure_after_the_start_deletes_an_unmarked_pod(self):
        with self.patched(), mock.patch.object(self.fake, 'publish', lambda nb: None):
            cid, rec = self.parked()
            job_record.write(dict(rec, park=False))
            code = self.resume(minutes='5')
        self.assertEqual(code, 1, self.all_text())
        self.assertEqual(self.fake.notebooks, {})
        self.assertEqual(job_record.ids('e2e'), [])
        self.assertIn('delete verified', (self.records() / 'spend.md').read_text())

    def test_the_start_is_tried_again_after_a_transient_error(self):
        original = self.fake.change
        failed = []

        def change(method, base, query, body):
            if 'Start' in query and not failed:
                failed.append(1)
                raise e2e_api.E2EError('E2E HTTP 502 on PUT %s: bad gateway' % base)
            return original(method, base, query, body)
        self.fake.change = change
        with self.patched():
            cid, rec = self.parked()
            self.assertEqual(self.resume(), 0, self.all_text())
        self.assertIn('start refused', self.printed.getvalue())

    def test_the_spend_line_of_a_resumed_session_counts_from_the_resume(self):
        spend = self.root / 'spend-all.md'
        with self.patched():
            cid, rec = self.parked()
            self.assertEqual(self.resume('--spend-file', str(spend), minutes='0.1'), 0, self.all_text())
        kept = job_record.read('e2e', cid)
        line = (self.records() / 'spend.md').read_text().strip().splitlines()[-1]
        self.assertEqual(line, spend.read_text().strip())
        self.assertIn('$1.10/h', line)  # the last GPU rate (1.0) and the disk (0.097), not 0 + disk
        self.assertIn('disk while parked before this run $0.10', line)
        self.assertIn('PARKED: stopped, disk kept', line)
        started = time.strftime('%H:%M', time.gmtime(kept['spend_from_epoch']))
        self.assertTrue(line.startswith('| %s-' % started), line)
        summary = json.loads((self.records() / kept['label'] / 'summary.json').read_text())
        self.assertEqual(summary['spend_from_epoch'], kept['spend_from_epoch'])
        self.assertLess(summary['cost_so_far'], 0.05)  # six seconds, not the first session's two hours
        self.assertLess(summary['minutes_billed'], 1)

    def test_cost_counts_from_the_resume_only(self):
        rec = dict(created_epoch=1000, disk_per_hour=0.5, phases=[[1000, 1.0], [2000, 0.0], [5000, 2.0]],
                   spend_from_epoch=5000)
        self.assertAlmostEqual(e2e_pod.cost_of(rec, 5000 + 3600), 2.0 + 0.5)
        del rec['spend_from_epoch']
        self.assertAlmostEqual(e2e_pod.cost_of(rec, 5000 + 3600), 1000 / 3600 + 2.0 + 0.5 * 7600 / 3600)

    def test_a_parked_end_names_the_last_gpu_rate(self):
        rec = dict(created_epoch=0, disk_per_hour=0.25, phases=[[0, 8.0], [100, 0.0]], id='1', count=8,
                   purpose='p')
        self.assertIn('$8.25/h', e2e_pod.spend_line(rec, 200, 3.0, 1.0, 'ok'))


class SweepTests(Base):
    def setUp(self):
        super().setUp()
        self.owned = self.fake.add_notebook('msokc-mine')
        self.orphan = self.fake.add_notebook('msokc-lost', status='stopped')
        self.other = self.fake.add_notebook('not-ours')
        self.fake.scripts.update({10: dict(name='msokc-mine-aa', text='x'), 11: dict(name='msokc-lost-bb', text='x'),
                                  12: dict(name='someone-script', text='x')})
        self.fake.datasets.append(dict(id=80, name='msokc-old-data'))

    def owner_record(self):
        now = time.time()
        job_record.write(dict(provider='e2e', id=self.owned, label='l', secret=SECRET, out='o', deadline_epoch=now + 600,
                              gpu='h200', count=1, created_epoch=now, queue='mine', script_id='10'))

    def test_lists_and_deletes_only_what_nothing_owns(self):
        with self.patched():
            self.owner_record()
            self.assertEqual(e2e_pod.main(['sweep']), 1)
            listing = self.printed.getvalue()
            self.assertEqual([c for c in self.fake.writes()], [])
            self.assertIn('container %s msokc-mine (ready): owned by pod mine' % self.owned, listing)
            self.assertIn('container %s msokc-lost (stopped): NOT OWNED' % self.orphan, listing)
            self.assertIn('start script 11 msokc-lost-bb: NOT OWNED', listing)
            self.assertIn('start script 10 msokc-mine-aa: owned', listing)
            self.assertIn('dataset 77 msokc-rv: kept', listing)
            self.assertIn('dataset 80 msokc-old-data: kept', listing)
            self.assertNotIn('not-ours', listing)
            self.assertNotIn('someone-script', listing)
            self.assertEqual(e2e_pod.main(['sweep', '--delete']), 0, listing)
        self.assertEqual(sorted(self.fake.notebooks), sorted([self.owned, self.other]))
        self.assertEqual(sorted(self.fake.scripts), [10, 12])
        self.assertEqual(len(self.fake.datasets), 2)

    def test_without_records_every_msokc_container_is_an_orphan(self):
        with self.patched():
            self.assertEqual(e2e_pod.main(['sweep', '--delete']), 0, self.printed.getvalue())
        self.assertEqual(list(self.fake.notebooks), [self.other])
        self.assertEqual(list(self.fake.scripts), [12])

    def test_an_overdue_record_is_pointed_at_stop(self):
        with self.patched():
            now = time.time()
            job_record.write(dict(provider='e2e', id=self.owned, label='l', secret=SECRET, out='o',
                                  deadline_epoch=now - 1000, gpu='h200', count=1, created_epoch=now - 2000,
                                  queue='mine', script_id='10'))
            e2e_pod.main(['sweep', '--delete'])
        self.assertIn('PAST ITS DEADLINE: run `e2e_pod.py stop --name mine`', self.printed.getvalue())
        self.assertIn(self.owned, self.fake.notebooks)

    def test_a_stale_record_is_reported(self):
        with self.patched():
            now = time.time()
            job_record.write(dict(provider='e2e', id='4242', label='l', secret=SECRET, out='o',
                                  deadline_epoch=now + 600, gpu='h200', count=1, created_epoch=now, queue='ghost'))
            e2e_pod.main(['sweep'])
        self.assertIn('job record e2e-4242 (pod ghost) has no container', self.printed.getvalue())

    def test_an_unreadable_script_list_is_said_and_containers_still_go(self):
        original = self.fake.get

        def get(base, query):
            if base == '/notebooks/init-script/':
                raise e2e_api.E2EError('E2E HTTP 404 on GET /notebooks/init-script/: not found')
            return original(base, query)
        self.fake.get = get
        with self.patched():
            self.assertEqual(e2e_pod.main(['sweep', '--delete']), 0, self.printed.getvalue())
        self.assertIn('the start script list could not be read', self.printed.getvalue())
        self.assertEqual(list(self.fake.notebooks), [self.other])


class RecordTests(unittest.TestCase):
    def test_job_record_knows_e2e(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {'MSOKC_JOBS_HOME': d}):
            now = time.time()
            rec = dict(provider='e2e', id='30301', label='l', secret=SECRET, out='o', deadline_epoch=now, gpu='h200',
                       count=1, created_epoch=now, queue='lab')
            path = job_record.write(rec)
            self.assertEqual(path.name, 'e2e-30301.json')
            self.assertEqual(job_record.ids('e2e'), ['30301'])
            self.assertEqual(job_record.ids('vast'), [])
            self.assertIn(SECRET, job_record.known_secrets())
            with self.assertRaises(job_record.NoRecord):
                job_record.path('e2e', 'not-a-number')

    def test_the_tool_holds_no_other_clients_key_and_calls_only_e2e_api(self):
        source = (GPU / 'e2e_pod.py').read_text()
        for word in ('VAST_API_KEY', 'RUNPOD_API_KEY', 'urllib.request', 'http.client'):
            self.assertNotIn(word, source)


if __name__ == '__main__':
    unittest.main()
