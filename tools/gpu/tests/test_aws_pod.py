"""Tests for aws_pod.py. No network: AWS is a fake, the tunnel is a local port, a real runner runs behind it. The fake reads the
user-data the tool sends, as the instance would (gunzip, cloud-config, env file), and starts the runner with what it finds.

  python3 -m unittest discover -s tools/gpu/tests -v
"""
import base64
import contextlib
import gzip
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import unittest
import urllib.error
from unittest import mock

GPU = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GPU))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import aws_pod  # noqa: E402
import batch_pod  # noqa: E402
import batch_runner  # noqa: E402
import job_record  # noqa: E402
import pod_shared  # noqa: E402
import vast_pod  # noqa: E402
import vast_runner  # noqa: E402
from test_batch_pod import FakeGuard, free_port, make_repo  # noqa: E402

KEY = 'AKIA' + 'Q' * 16
SECRET_KEY = 'wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY'
SESSION = 'FwoGZXIvYXdzE' + 'z' * 40
HF = 'hf_' + 'Q' * 34
REAL_SLEEP = time.sleep
H200 = [{'name': 'NVIDIA H200', 'memory_mib': 143771.0, 'power_limit_w': 700.0}]
A10G = [{'name': 'NVIDIA A10G', 'memory_mib': 23028.0, 'power_limit_w': 300.0}]
AMI = 'ami-0123456789abcdef0'
ENV = {'AWS_ACCESS_KEY_ID': KEY, 'AWS_SECRET_ACCESS_KEY': SECRET_KEY, 'HF_TOKEN': HF}
_ENV = []


def setUpModule():
    """No test may read a real credential from the environment of whoever runs it (this container holds 14-character
    placeholders in AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY)."""
    patch = mock.patch.dict(os.environ)
    patch.start()
    _ENV.append(patch)
    for name in list(os.environ):
        if name.startswith('AWS_') and name != 'AWS_CA_BUNDLE' or name == 'HF_TOKEN':
            del os.environ[name]


def tearDownModule():
    _ENV.pop().stop()


def topology_text(n=8):
    names = ['GPU%d' % i for i in range(n)]
    rows = ['\t' + '\t'.join(names)]
    for i, name in enumerate(names):
        rows.append(name + '\t' + '\t'.join(' X ' if i == j else 'NV18' for j in range(n)))
    return '\n'.join(rows) + '\n'


def parse_files(text):
    """The write_files entries of our cloud-config, read the way cloud-init reads them: {path: (perms, content, b64)}."""
    found, current, in_content = {}, None, False
    for line in text.splitlines():
        if line.startswith('runcmd:'):
            break
        m = re.match(r'  - path: (.*)', line)
        if m:
            current = dict(path=m.group(1), perms=None, lines=[], b64=False)
            found[current['path']] = current
            in_content = False
        elif current and not in_content:
            if line.startswith('    permissions:'):
                current['perms'] = line.split('"')[1]
            elif line.startswith('    encoding: b64'):
                current['b64'] = True
            elif line.startswith('    content: |'):
                in_content = True
        elif current and in_content:
            current['lines'].append(line[6:] if line.startswith('      ') else '')
    out = {}
    for path, f in found.items():
        content = '\n'.join(f['lines']) + '\n'
        out[path] = (f['perms'], base64.b64decode(content.strip()) if f['b64'] else content.encode(), f['b64'])
    return out


def aws_error(code, message='x', action='RunInstances', region='eu-north-1', status=400):
    return aws_pod.AwsError(action, region, status, code, message, 'req-1')


def args(**kw):
    base = dict(type='p5en.48xlarge', minutes=10.0, region='eu-north-1', zone=None, max_price=None, max_cost=None,
                root_gib=None, ami=None, subnet_id=None, tries=3, regions=3, out='/tmp/x', dry_run=False, cmd='true', path=None,
                upload=[], upload_ignored=[], image='digest', require_hf_token=False, purpose=None, spend_file=None,
                sync_every=None, sync_max_mb=64)
    base.update(kw)
    return type('A', (), base)()


class SignatureTests(unittest.TestCase):
    """AWS's published Signature Version 4 test suite (copied from botocore's tests; see the JSON file's `source`)."""

    @staticmethod
    def parse(req):
        head, _, rest = req.partition('\n')
        method, target = head.split(' ', 1)[0], head.split(' ', 1)[1].rsplit(' ', 1)[0]
        lines, headers, i = rest.split('\n'), [], 0
        while i < len(lines) and lines[i] != '':
            if lines[i][:1] in (' ', '\t') and headers:
                headers[-1] = (headers[-1][0], headers[-1][1] + '\n' + lines[i])
            else:
                name, _, value = lines[i].partition(':')
                headers.append((name, value))
            i += 1
        path, _, query = target.partition('?')
        return method, path, query, headers, '\n'.join(lines[i + 1:]).encode() if i < len(lines) else b''

    def test_every_vector_gives_the_published_canonical_request_string_to_sign_and_header(self):
        data = json.loads((Path(__file__).parent / 'aws_sigv4_vectors.json').read_text())
        self.assertGreaterEqual(len(data['vectors']), 20)
        for v in data['vectors']:
            with self.subTest(v['name']):
                method, path, query, headers, body = self.parse(v['req'])
                auth, creq, sts = aws_pod.authorization(data['access'], data['secret'], data['region'], data['service'],
                                                        method, path, query, headers, body)
                self.assertEqual(creq, v['creq'])
                self.assertEqual(sts, v['sts'])
                self.assertEqual(auth, v['authz'])

    def test_signing_key_matches_the_documented_derivation(self):
        # https://docs.aws.amazon.com/IAM/latest/UserGuide/reference_sigv-create-signed-request.html (derive a signing key)
        key = aws_pod.signing_key('wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY', '20120215', 'us-east-1', 'iam')
        self.assertEqual(key.hex(), 'f4780e2d9f65fa895f9c67b32ce1baf0b0d8a43505a000a1a9e090d414db404d')


class FakeResponse:
    def __init__(self, body, status=200):
        self.body, self.status = body, status

    def read(self, n=-1):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class FakeOpener:
    def __init__(self, reply):
        self.reply, self.requests = reply, []

    def open(self, request, timeout=None):
        self.requests.append(request)
        if isinstance(self.reply, Exception):
            raise self.reply
        return FakeResponse(self.reply)


def http_error(code, body):
    return urllib.error.HTTPError('https://x', code, 'err', {}, io.BytesIO(body.encode()))


class ApiTests(unittest.TestCase):
    def setUp(self):
        patch = mock.patch.dict(os.environ, dict(ENV, AWS_SESSION_TOKEN=SESSION))
        patch.start()
        self.addCleanup(patch.stop)
        batch_pod.SECRETS[:] = []

    def test_the_request_is_signed_and_the_secret_never_leaves(self):
        opener = FakeOpener(b'<DescribeRegionsResponse xmlns="http://ec2.amazonaws.com/doc/2016-11-15/"><requestId>r</requestId>'
                            b'<regionInfo><item><regionName>eu-north-1</regionName></item></regionInfo></DescribeRegionsResponse>')
        data = aws_pod.signed_send('ec2', 'eu-north-1', 'DescribeRegions', b'Action=DescribeRegions', 'application/x-www-form-urlencoded',
                                   opener=opener, now=lambda: 1_700_000_000)
        self.assertIn(b'regionName', data)
        request = opener.requests[0]
        self.assertEqual(request.full_url, 'https://ec2.eu-north-1.amazonaws.com/')
        headers = {k.lower(): v for k, v in request.header_items()}
        self.assertRegex(headers['authorization'], r'^AWS4-HMAC-SHA256 Credential=%s/20231114/eu-north-1/ec2/aws4_request, '
                                                   r'SignedHeaders=content-type;host;x-amz-date;x-amz-security-token, Signature=[0-9a-f]{64}$' % KEY)
        self.assertEqual(headers['x-amz-date'], '20231114T221320Z')
        self.assertEqual(headers['x-amz-security-token'], SESSION)
        everything = json.dumps(headers) + request.data.decode()
        self.assertNotIn(SECRET_KEY, everything)
        self.assertIn(SECRET_KEY, batch_pod.SECRETS)  # hidden in anything printed

    def test_no_session_token_header_without_a_token(self):
        os.environ.pop('AWS_SESSION_TOKEN')
        opener = FakeOpener(b'<R/>')
        aws_pod.signed_send('ec2', 'eu-north-1', 'DescribeRegions', b'x', 'text/plain', opener=opener)
        self.assertNotIn('x-amz-security-token', {k.lower() for k, _ in opener.requests[0].header_items()})

    def test_a_signature_goes_only_to_aws_hosts_of_the_four_services(self):
        for service, region in (('ec2', 'eu-north-1.evil.com'), ('ec2', 'evil'), ('s3', 'eu-north-1'), ('ec2', 'eu-north-1/x')):
            with self.assertRaises(RuntimeError):
                aws_pod.signed_send(service, region, 'A', b'x', 'text/plain', opener=FakeOpener(b'<R/>'))

    def test_credentials_are_checked_and_the_placeholders_refused(self):
        self.assertEqual(aws_pod.credentials(), (KEY, SECRET_KEY, SESSION))
        for name, value in (('AWS_ACCESS_KEY_ID', 'short'), ('AWS_SECRET_ACCESS_KEY', 'x' * 14), ('AWS_SESSION_TOKEN', 'a b')):
            with mock.patch.dict(os.environ, {name: value}), self.assertRaises(batch_pod.Refused):
                aws_pod.credentials()
        with mock.patch.dict(os.environ, {'AWS_ACCESS_KEY_ID': ''}), self.assertRaises(batch_pod.Refused) as caught:
            aws_pod.credentials()
        self.assertIn('AWS_ACCESS_KEY_ID', str(caught.exception))
        self.assertNotIn(SECRET_KEY, str(caught.exception))

    def test_an_ec2_error_names_the_action_the_region_and_the_code(self):
        body = ('<Response><Errors><Error><Code>InsufficientInstanceCapacity</Code><Message>We currently do not have sufficient '
                'p5en.48xlarge capacity %s</Message></Error></Errors><RequestID>abc-123</RequestID></Response>' % SECRET_KEY)
        opener = FakeOpener(http_error(500, body))
        with self.assertRaises(aws_pod.AwsError) as caught:
            aws_pod.signed_send('ec2', 'ca-central-1', 'RunInstances', b'x', 'text/plain', opener=opener)
        error = caught.exception
        text = str(error)
        self.assertEqual((error.code, error.status, error.action, error.region, error.request_id),
                         ('InsufficientInstanceCapacity', 500, 'RunInstances', 'ca-central-1', 'abc-123'))
        for part in ('RunInstances', 'ca-central-1', 'InsufficientInstanceCapacity', 'HTTP 500', 'abc-123'):
            self.assertIn(part, text)
        self.assertNotIn(SECRET_KEY, text)  # masked
        self.assertIn('hint', error.saved())

    def test_sts_and_json_errors_and_an_empty_body(self):
        sts = b'<ErrorResponse><Error><Type>Sender</Type><Code>InvalidAction</Code><Message>no</Message></Error><RequestId>q</RequestId></ErrorResponse>'
        self.assertEqual(aws_pod.error_from(sts, 400, 'X', 'eu-north-1').code, 'InvalidAction')
        js = b'{"__type":"com.amazonaws.servicequotas#AccessDeniedException","Message":"not allowed"}'
        e = aws_pod.error_from(js, 400, 'ListServiceQuotas', 'eu-north-1')
        self.assertEqual((e.code, e.detail), ('AccessDeniedException', 'not allowed'))
        empty = aws_pod.error_from(b'', 503, 'DescribeInstances', 'eu-north-1')
        self.assertIn('(empty reply body)', str(empty))
        junk = aws_pod.error_from(b'<html>' + b'x' * 500, 502, 'A', 'r')
        self.assertLessEqual(len(junk.detail), 130)

    def test_a_reply_with_a_doctype_is_refused(self):
        with self.assertRaises(RuntimeError):
            aws_pod.parse_xml(b'<!DOCTYPE x [<!ENTITY a "b">]><x/>')

    def test_xml_becomes_lists_and_records(self):
        xml = (b'<DescribeInstancesResponse xmlns="http://ec2.amazonaws.com/doc/2016-11-15/"><requestId>r</requestId><reservationSet>'
               b'<item><instancesSet><item><instanceId>i-0abc1234</instanceId><instanceType>p5en.48xlarge</instanceType>'
               b'<instanceState><code>16</code><name>running</name></instanceState><ipAddress>203.0.113.7</ipAddress>'
               b'<instanceLifecycle>spot</instanceLifecycle><spotInstanceRequestId>sir-1</spotInstanceRequestId>'
               b'<placement><availabilityZone>eu-north-1a</availabilityZone></placement><stateReason><code>Server.SpotInstanceTermination</code>'
               b'<message>Spot instance termination</message></stateReason>'
               b'<tagSet><item><key>msokc-label</key><value>L1</value></item></tagSet></item></instancesSet></item></reservationSet>'
               b'<groupSet/></DescribeInstancesResponse>')
        opener = FakeOpener(xml)
        with mock.patch.object(aws_pod.bp, 'OPENER', opener):
            reply = aws_pod.call('ec2', 'eu-north-1', 'DescribeInstances', {'InstanceId.1': 'i-0abc1234'})
        record = aws_pod.instance_record(aws_pod.items(aws_pod.items(reply['reservationSet'])[0]['instancesSet'])[0])
        self.assertEqual((record['id'], record['state'], record['ip'], record['lifecycle'], record['zone']),
                         ('i-0abc1234', 'running', '203.0.113.7', 'spot', 'eu-north-1a'))
        self.assertEqual((record['reason_code'], record['tags']), ('Server.SpotInstanceTermination', {'msokc-label': 'L1'}))
        self.assertEqual(aws_pod.items(reply['groupSet']), [])
        body = opener.requests[0].data.decode()
        self.assertIn('Action=DescribeInstances', body)
        self.assertIn('Version=2016-11-15', body)
        self.assertIn('InstanceId.1=i-0abc1234', body)

    def test_json_services_use_a_target_header(self):
        opener = FakeOpener(b'{"Quotas": []}')
        with mock.patch.object(aws_pod.bp, 'OPENER', opener):
            reply = aws_pod.call('servicequotas', 'eu-north-1', 'ListServiceQuotas', payload={'ServiceCode': 'ec2'})
        self.assertEqual(reply, {'Quotas': []})
        request = opener.requests[0]
        headers = {k.lower(): v for k, v in request.header_items()}
        self.assertEqual(headers['x-amz-target'], 'ServiceQuotasV20190624.ListServiceQuotas')
        self.assertEqual(headers['content-type'], 'application/x-amz-json-1.1')
        self.assertEqual(json.loads(request.data), {'ServiceCode': 'ec2'})

    def test_throttling_is_retried_a_denied_call_is_not_and_run_instances_is_never(self):
        calls = []

        def flaky(*a, **k):
            calls.append(a[2])
            if len(calls) < 3:
                raise aws_error('RequestLimitExceeded', action='DescribeInstances', status=503)
            return b'<R><x>1</x></R>'
        with mock.patch.object(aws_pod, 'signed_send', flaky), mock.patch.object(aws_pod.time, 'sleep', lambda s: None):
            self.assertEqual(aws_pod.ec2('eu-north-1', 'DescribeInstances'), {'x': '1'})
        self.assertEqual(len(calls), 3)
        calls.clear()
        with mock.patch.object(aws_pod, 'signed_send', mock.Mock(side_effect=aws_error('UnauthorizedOperation'))) as sent, \
                self.assertRaises(aws_pod.AwsError):
            aws_pod.ec2('eu-north-1', 'DescribeInstances')
        self.assertEqual(sent.call_count, 1)
        with mock.patch.object(aws_pod, 'signed_send', mock.Mock(side_effect=aws_error('InternalError', status=500))) as sent, \
                self.assertRaises(aws_pod.AwsError):
            aws_pod.ec2('eu-north-1', 'RunInstances', {})
        self.assertEqual(sent.call_count, 1)

    def test_trace_prints_one_line_without_query_or_key(self):
        err = io.StringIO()
        with mock.patch.dict(aws_pod.TRACE, {'on': True}), contextlib.redirect_stderr(err):
            aws_pod.signed_send('ec2', 'eu-north-1', 'DescribeRegions', b'Action=X&UserData=' + HF.encode(), 'text/plain',
                                opener=FakeOpener(b'<R/>'))
        lines = err.getvalue().strip().splitlines()
        self.assertEqual(len(lines), 1)
        self.assertRegex(lines[0], r'^\d\d:\d\d:\d\dZ TRACE DescribeRegions eu-north-1 200 \d+ms$')
        self.assertNotIn(HF, err.getvalue())

    def test_filters_and_numbers(self):
        self.assertEqual(aws_pod.filters(tag_msokc_label='L', instance_state_name=['a', 'b']),
                         {'Filter.1.Name': 'tag:msokc-label', 'Filter.1.Value.1': 'L', 'Filter.2.Name': 'instance-state-name',
                          'Filter.2.Value.1': 'a', 'Filter.2.Value.2': 'b'})
        self.assertEqual(aws_pod.numbered('InstanceId', ['i-1', 'i-2']), {'InstanceId.1': 'i-1', 'InstanceId.2': 'i-2'})

    def test_authorization_failure_is_decoded_when_aws_gives_an_encoded_message(self):
        error = aws_error('UnauthorizedOperation', 'You are not authorized to perform this operation. Encoded authorization '
                                                    'failure message: ABCdef123')
        reply = {'DecodeAuthorizationMessageResult': {'DecodedMessage': '{"allowed":false,"principal":{"accountId":"123456789012"},'
                                                                         '"explicitDeny":false,"action":"ec2:RunInstances"}'}}
        with mock.patch.object(aws_pod, 'call', return_value=reply) as called:
            text = aws_pod.decode_authorization('eu-north-1', error)
        self.assertEqual(called.call_args[0][:3], ('sts', 'eu-north-1', 'DecodeAuthorizationMessage'))
        self.assertIn('ec2:RunInstances', text)
        self.assertNotIn('123456789012', text)
        self.assertEqual(aws_pod.decode_authorization('r', aws_error('UnauthorizedOperation', 'no code here')), '')


FEED = {'config': {'regions': [
    {'region': 'eu-north-1', 'instanceTypes': [{'sizes': [
        {'size': 'p5en.48xlarge', 'valueColumns': [{'name': 'linux', 'prices': {'USD': '6.7727'}}, {'name': 'mswin', 'prices': {'USD': 'N/A*'}}]},
        {'size': 'p5e.48xlarge', 'valueColumns': [{'name': 'linux', 'prices': {'USD': '14.9616'}}]},
        {'size': 'g5.xlarge', 'valueColumns': [{'name': 'linux', 'prices': {'USD': '0.5029'}}]}]}]},
    {'region': 'ca-central-1', 'instanceTypes': [{'sizes': [
        {'size': 'p5en.48xlarge', 'valueColumns': [{'name': 'linux', 'prices': {'USD': '17.706'}}]}]}]},
    {'region': 'eu-south-2', 'instanceTypes': [{'sizes': [
        {'size': 'p5en.48xlarge', 'valueColumns': [{'name': 'linux', 'prices': {'USD': '20.1785'}}]}]}]},
    {'region': 'af-south-1', 'instanceTypes': [{'sizes': [
        {'size': 'p5en.48xlarge', 'valueColumns': [{'name': 'linux', 'prices': {'USD': 'N/A*'}}]}]}]},
    {'region': 'us-west-2-lax-1', 'instanceTypes': [{'sizes': [
        {'size': 'p5en.48xlarge', 'valueColumns': [{'name': 'linux', 'prices': {'USD': '1.0'}}]}]}]}]}}


class FeedAndPlanTests(unittest.TestCase):
    def feed(self, opener=None):
        return aws_pod.spot_feed(opener=opener or FakeOpener(json.dumps(FEED).encode()))

    def test_the_feed_gives_linux_prices_per_region_and_skips_local_zones_and_na(self):
        found = self.feed()
        self.assertEqual(found[('p5en.48xlarge', 'eu-north-1')], 6.7727)
        self.assertNotIn(('p5en.48xlarge', 'us-west-2-lax-1'), found)
        self.assertNotIn(('p5en.48xlarge', 'af-south-1'), found)
        self.assertEqual(aws_pod.feed_rows(found, 'p5en.48xlarge'),
                         [('eu-north-1', 6.7727), ('ca-central-1', 17.706), ('eu-south-2', 20.1785)])

    def test_the_feed_is_asked_with_a_browser_agent_and_no_key(self):
        opener = FakeOpener(json.dumps(FEED).encode())
        aws_pod.spot_feed(opener=opener)
        headers = {k.lower(): v for k, v in opener.requests[0].header_items()}
        self.assertTrue(headers['user-agent'].startswith('Mozilla/5.0'))
        self.assertNotIn('authorization', headers)

    def test_an_empty_or_broken_feed_is_an_error(self):
        with self.assertRaises(RuntimeError):
            aws_pod.spot_feed(opener=FakeOpener(b'{"config": {"regions": []}}'))
        with self.assertRaises(RuntimeError):
            aws_pod.spot_feed(opener=FakeOpener(b'not json'))

    def test_price_lists_cheapest_first_with_no_key(self):
        out = io.StringIO()
        found = self.feed()
        with mock.patch.object(aws_pod, 'spot_feed', lambda: found), contextlib.redirect_stdout(out), \
                mock.patch.dict(os.environ, {}, clear=False):
            code = aws_pod.main(['price', '--minutes', '75'])
        text = out.getvalue()
        self.assertEqual(code, 0)
        order = [line.split()[1] for line in text.splitlines() if line.startswith('  p5')]
        self.assertEqual(order, ['eu-north-1', 'eu-north-1', 'ca-central-1', 'eu-south-2'])
        self.assertIn('p5e.48xlarge', text)
        self.assertIn('(no key set', text)

    def test_price_plan_arithmetic_and_refusals(self):
        plan = aws_pod.price_plan('p5en.48xlarge', 6.7727, 12.0, 75, 150)
        extras = 150 * aws_pod.EBS_GB_MONTH / 730 + 0.005
        self.assertAlmostEqual(plan['extras'], extras)
        self.assertAlmostEqual(plan['hourly'], 6.7727 + extras)
        self.assertAlmostEqual(plan['cap_spot'], int((12.0 - extras) * 10000) / 10000)
        self.assertAlmostEqual(plan['worst_cost'], (plan['cap_spot'] + extras) * (75 + 2 + 1) / 60)
        with self.assertRaises(batch_pod.Refused) as caught:
            aws_pod.price_plan('p5en.48xlarge', 17.7, 12.0, 75, 150)
        self.assertIn('above the cap', str(caught.exception))
        with self.assertRaises(batch_pod.Refused):
            aws_pod.price_plan('p5en.48xlarge', 0.01, 0.01, 75, 150)

    def test_run_params_hold_no_credential_no_key_pair_and_end_by_terminate(self):
        p = aws_pod.run_params('msokc-aws-L', 'p5en.48xlarge', AMI, '/dev/sda1', 150, 'subnet-0abc1234', 'QUJD', 11.9744, True)
        self.assertEqual(p['InstanceInitiatedShutdownBehavior'], 'terminate')
        self.assertEqual(p['InstanceMarketOptions.MarketType'], 'spot')
        self.assertEqual(p['InstanceMarketOptions.SpotOptions.SpotInstanceType'], 'one-time')
        self.assertEqual(p['InstanceMarketOptions.SpotOptions.InstanceInterruptionBehavior'], 'terminate')
        self.assertEqual(p['InstanceMarketOptions.SpotOptions.MaxPrice'], '11.9744')
        self.assertEqual((p['MetadataOptions.HttpTokens'], p['MetadataOptions.HttpPutResponseHopLimit']), ('required', '1'))
        self.assertEqual((p['BlockDeviceMapping.1.Ebs.VolumeType'], p['BlockDeviceMapping.1.Ebs.DeleteOnTermination']), ('gp3', 'true'))
        self.assertEqual(p['NetworkInterface.1.AssociatePublicIpAddress'], 'true')
        self.assertEqual(p['NetworkInterface.1.DeleteOnTermination'], 'true')
        for name in p:
            self.assertFalse(name.startswith(('IamInstanceProfile', 'KeyName', 'SecurityGroup')), name)
        self.assertLessEqual(len(p['ClientToken']), 64)
        again = aws_pod.run_params('msokc-aws-L', 'p5en.48xlarge', AMI, '/dev/sda1', 150, 's', 'x', None)
        self.assertEqual(p['ClientToken'], again['ClientToken'])  # a repeated call cannot start a second instance
        other = aws_pod.run_params('msokc-aws-L', 'p5en.48xlarge', AMI, '/dev/sda1', 150, 's', 'x', None, True, 'eu-north-1c')
        self.assertNotEqual(p['ClientToken'], other['ClientToken'])  # a second zone is a different request
        kinds = {p['TagSpecification.%d.ResourceType' % n] for n in range(1, 5)}
        self.assertEqual(kinds, {'instance', 'volume', 'network-interface', 'spot-instances-request'})
        for n in range(1, 5):
            self.assertEqual(p['TagSpecification.%d.Tag.3.Key' % n], 'msokc-label')
        demand = aws_pod.run_params('L', 'g5.xlarge', AMI, '/dev/sda1', 100, 'subnet-0abc1234', 'x', None, False)
        self.assertFalse([n for n in demand if n.startswith('InstanceMarketOptions')])


class UserDataTests(unittest.TestCase):
    def build(self, **kw):
        deadline = time.time() + 600
        env = aws_pod.instance_env(b'bundle', 'd' * 64, 'echo hi', 's' * 64, deadline, 10, 120, 8, 0, kw.pop('hf', HF))
        files = aws_pod.files_for(env, batch_pod.IMAGES['digest'], deadline, 10, **kw)
        return aws_pod.render(files), files

    def test_the_default_user_data_fits_with_room_for_a_bundle(self):
        text, _ = self.build()
        raw = aws_pod.user_data_bytes(text)
        self.assertLess(len(raw), 14_000)
        aws_pod.check_userdata_size(raw)

    def test_gzip_round_trip_is_what_cloud_init_reads(self):
        text, _ = self.build()
        raw = aws_pod.user_data_bytes(text)
        self.assertEqual(raw[:2], b'\x1f\x8b')
        self.assertEqual(gzip.decompress(raw).decode(), text)
        self.assertTrue(text.startswith('#cloud-config\n'))
        self.assertEqual(aws_pod.user_data_bytes(text), raw)  # the same bytes every time (mtime 0)

    def test_the_limit_is_on_the_raw_gzipped_bytes_and_refuses_before_any_call(self):
        text, _ = self.build(pad=1000)
        aws_pod.check_userdata_size(aws_pod.user_data_bytes(text))  # still fits
        text, _ = self.build(pad=9000)
        with self.assertRaises(batch_pod.Refused) as caught:
            aws_pod.check_userdata_size(aws_pod.user_data_bytes(text))
        self.assertIn('16384', str(caught.exception))
        self.assertIn('raw, before base64', str(caught.exception))

    def test_files_and_permissions_as_cloud_init_sees_them(self):
        text, _ = self.build()
        files = parse_files(text)
        self.assertEqual({p: f[0] for p, f in files.items()},
                         {'/opt/msokc/boot.sh': '0700', '/opt/msokc/settings': '0600', '/opt/msokc/env': '0600',
                          '/opt/msokc/runners.tar.xz': '0600'})
        env = dict(l.split('=', 1) for l in files['/opt/msokc/env'][1].decode().splitlines())
        self.assertEqual(env['HF_TOKEN'], HF)
        self.assertNotIn('MSOKC_RUNNER', env)
        settings = dict(l.split('=', 1) for l in files['/opt/msokc/settings'][1].decode().splitlines())
        self.assertEqual((settings['MODE'], settings['EXPECT_DISKS'], settings['GRACE']), ('container', '8', '120'))

    def test_the_cloud_config_parses_as_yaml(self):
        try:
            import yaml
        except ImportError:
            self.skipTest('PyYAML is not installed')
        text, _ = self.build()
        data = yaml.safe_load(text)
        self.assertEqual([f['path'] for f in data['write_files']],
                         ['/opt/msokc/boot.sh', '/opt/msokc/settings', '/opt/msokc/env', '/opt/msokc/runners.tar.xz'])
        self.assertEqual(data['write_files'][3]['encoding'], 'b64')
        self.assertIn('boot.sh', data['runcmd'][0][2])

    def test_the_runners_in_the_user_data_are_the_real_ones_less_comments_and_docstrings(self):
        text, _ = self.build()
        blob = parse_files(text)['/opt/msokc/runners.tar.xz'][1]
        with tarfile.open(fileobj=io.BytesIO(blob), mode='r:xz') as tar:
            names = sorted(tar.getnames())
            self.assertEqual(names, ['batch_runner.py', 'vast_runner.py'])
            for name in names:
                sent = tar.extractfile(name).read().decode()
                real = (GPU / name).read_text()
                compile(sent, name, 'exec')
                self.assertLess(len(sent), len(real))
                self.assertEqual(pod_shared.ast_without_docstrings(sent), pod_shared.ast_without_docstrings(real), name)

    def test_the_boot_script_parses_and_does_what_the_design_says(self):
        check = subprocess.run(['bash', '-n'], input=aws_pod.BOOT_SH.encode(), capture_output=True)
        self.assertEqual(check.returncode, 0, check.stderr)
        boot = aws_pod.BOOT_SH
        self.assertIn('shutdown -P now', boot)
        code = '\n'.join(l for l in boot.splitlines() if not l.lstrip().startswith('#'))
        self.assertNotRegex(code, r'\bhalt\b')  # `halt` does not shut down an EC2 instance
        self.assertIn('MSOKC-SPOT-NOTICE', boot)
        self.assertIn('spot/instance-action', boot)
        self.assertIn('X-aws-ec2-metadata-token', boot)
        self.assertIn('Instance Storage', boot)
        self.assertIn('--level=0', boot)
        self.assertIn('mount --bind /workspace/docker /var/lib/docker', boot)
        self.assertIn('mount --bind /workspace/containerd /var/lib/containerd', boot)
        self.assertIn('--gpus all --ipc=host', boot)
        self.assertIn('/dev/ttyS0', boot)
        self.assertNotIn('aws ', boot)  # no AWS CLI, no credential
        probe = subprocess.run(['bash', '-n'], input=aws_pod.PROBE_CMD.encode(), capture_output=True)
        self.assertEqual(probe.returncode, 0, probe.stderr)

    def test_redaction_hides_secrets_and_long_values(self):
        text, files = self.build()
        shown = aws_pod.render(files, redact=True)
        self.assertNotIn(HF, shown)
        self.assertIn('HF_TOKEN=<hidden, %d chars>' % len(HF), shown)
        self.assertIn('MSOKC_SECRET=<hidden, 64 chars>', shown)
        self.assertIn('chars of base64', shown)

    def test_the_boot_script_runs_in_a_sandbox_with_fake_tools(self):
        """Run boot.sh with stand-ins for the machine's tools and check the order of what it does and says."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        bindir = root / 'bin'
        bindir.mkdir()
        log = root / 'log'
        for name, body in {
                'lsblk': 'echo "/dev/nvme1n1 Amazon EC2 NVMe Instance Storage"; echo "/dev/nvme2n1 Amazon EC2 NVMe Instance Storage"; '
                         'echo "/dev/nvme0n1 Amazon Elastic Block Store"',
                'systemd-run': 'echo systemd-run "$@" >> %s' % log, 'mdadm': 'echo mdadm "$@" >> %s' % log,
                'mkfs.xfs': 'echo mkfs.xfs "$@" >> %s' % log, 'mount': 'echo mount "$@" >> %s' % log,
                'umount': 'true', 'wipefs': 'true', 'systemctl': 'echo systemctl "$@" >> %s' % log, 'yes': 'true',
                'docker': 'echo docker "$@" >> %s; [ "$1" = info ] && echo nvidia; true' % log, 'nvidia-smi': 'echo GPU 0',
                'dd': 'echo "1 copied, 3.2 GB/s" >&2', 'tar': 'true', 'curl': 'true', 'df': 'echo "x 1T 1 1T 1% /workspace"',
                'python3': 'echo python3 "$@" >> %s' % log, 'tee': 'cat >> %s' % (root / 'serial'), 'date': 'echo 1000',
                'mkdir': 'true', 'rm': 'true', 'sleep': 'true', 'nvidia-ctk': 'true', 'apt-get': 'true'}.items():
            path = bindir / name
            path.write_text('#!/bin/bash\n' + body + '\n')
            path.chmod(0o755)
        settings = root / 'settings'
        settings.write_text('IMAGE=img\nDEADLINE=2000\nMINUTES=10\nGRACE=120\nMODE=container\nEXPECT_DISKS=8\n')
        script = aws_pod.BOOT_SH.replace('/opt/msokc/settings', str(settings)).replace('/dev/ttyS0', str(root / 'tty')) \
            .replace('/opt/msokc/', str(root) + '/').replace('/workspace', str(root / 'ws')) \
            .replace('/var/lib/docker', str(root / 'vd')).replace('/var/lib/containerd', str(root / 'vc'))
        (root / 'tty').write_text('')
        (root / 'boot.sh').write_text(script)
        subprocess.run(['bash', str(root / 'boot.sh')], env=dict(PATH=str(bindir) + ':/usr/bin:/bin'), capture_output=True,
                       timeout=60, cwd=str(root))
        said = (root / 'serial').read_text()
        self.assertIn('instance store devices: 2 (expected 8)', said)
        self.assertIn('ERROR: fewer instance store devices than expected', said)
        calls = log.read_text()
        self.assertIn('mdadm --create /dev/md/msokc --level=0 --raid-devices=2', calls)
        self.assertIn('/dev/nvme1n1 /dev/nvme2n1', calls)
        self.assertNotIn('/dev/nvme0n1', calls)  # the EBS root is never touched
        self.assertIn('systemd-run --unit=msokc-deadline', calls)
        self.assertIn('docker pull img', calls)
        self.assertIn('docker run -d --name msokc --gpus all --ipc=host', calls)
        self.assertLess(calls.index('mdadm --create'), calls.index('docker pull'))


class FakeAws:
    """AWS as aws_pod.call sees it, with a real runner behind the 'tunnel'. The fake instance reads its user-data."""

    def __init__(self, root, gpus=None, topo=None, run_error=None, keep=False, lost_reply=False, tunnel_dead=False,
                 keep_volumes=False, undeletable_volumes=False, state_after=None, states=None, not_yet=0, kill_on_stop=False,
                 zone_prices=None, quota=384, scores=True, spot_stays_open=False, notice_after=None, reason=None,
                 run_errors=None, ami_param_fails=False, regions=('eu-north-1', 'ca-central-1', 'us-east-1')):
        self.regions = regions
        self.root, self.gpus, self.topo = root, gpus or H200 * 8, topo or vast_runner.parse_topology(topology_text())
        self.run_error, self.keep, self.lost_reply, self.tunnel_dead = run_error, keep, lost_reply, tunnel_dead
        self.keep_volumes, self.undeletable_volumes, self.state_after, self.states = keep_volumes, undeletable_volumes, state_after, states
        self.not_yet, self.kill_on_stop, self.quota, self.scores = not_yet, kill_on_stop, quota, scores
        self.zone_prices = zone_prices or {'eu-north-1a': 7.10, 'eu-north-1b': 6.80, 'eu-north-1c': 9.50}
        self.spot_stays_open, self.notice_after, self.reason = spot_stays_open, notice_after, reason
        self.run_errors = list(run_errors or [])  # one error per RunInstances call, in order
        self.ami_param_fails = ami_param_fails
        self.calls, self.created, self.instances, self.volumes, self.enis, self.spot = [], [], {}, {}, {}, {}
        self.terminated, self.cancelled, self.deleted_volumes = [], [], []
        self.server = self.runner = None
        self.port = free_port()
        self.guard = FakeGuard()
        self.env = {}
        self.params = None
        self.reads = {}

    # the API
    def call(self, service, region, action, params=None, payload=None, tries=3, timeout=30):
        params = params or {}
        self.calls.append((service, action))
        if service == 'ssm':
            if self.ami_param_fails:
                raise aws_error('AccessDeniedException', 'no', 'GetParameter')
            return {'Parameter': {'Value': AMI}}
        if service == 'servicequotas':
            if action == 'ListServiceQuotas':
                return {'Quotas': [
                    {'QuotaName': 'All P Spot Instance Requests', 'QuotaCode': 'L-7212CCBC', 'Value': self.quota, 'Adjustable': True},
                    {'QuotaName': 'Running On-Demand P instances', 'QuotaCode': 'L-417A185B', 'Value': 0.0, 'Adjustable': True},
                    {'QuotaName': 'All G and VT Spot Instance Requests', 'QuotaCode': 'L-3819A6DF', 'Value': 8.0, 'Adjustable': True},
                    {'QuotaName': 'Running On-Demand G and VT instances', 'QuotaCode': 'L-DB2E81BA', 'Value': 0.0, 'Adjustable': True},
                    {'QuotaName': 'Running On-Demand Standard (A, C, D, H, I, M, R, T, Z) instances', 'QuotaCode': 'L-1216C47A', 'Value': 5.0}]}
            return {'RequestedQuotas': [{'QuotaName': 'All P Spot Instance Requests', 'DesiredValue': 192, 'Status': 'PENDING'}]}
        if service == 'sts':
            return {'DecodeAuthorizationMessageResult': {'DecodedMessage': '{"action":"ec2:RunInstances","allowed":false}'}}
        handler = getattr(self, 'ec2_' + action, None)
        if handler is None:
            raise AssertionError(('unhandled', action))
        return handler(region, params)

    def ec2_DescribeRegions(self, region, p):
        return {'regionInfo': [{'regionName': r} for r in self.regions]}

    def ec2_DescribeInstanceTypeOfferings(self, region, p):
        return {'instanceTypeOfferingSet': [{'location': z} for z in sorted(self.zone_prices)]}

    def ec2_DescribeAvailabilityZones(self, region, p):
        return {'availabilityZoneInfo': [{'zoneName': z, 'zoneId': 'eun1-az%d' % (i + 1)} for i, z in enumerate(sorted(self.zone_prices))]}

    def ec2_DescribeSpotPriceHistory(self, region, p):
        rows = []
        for z, price in sorted(self.zone_prices.items()):
            rows.append({'availabilityZone': z, 'spotPrice': str(price + 1), 'timestamp': '2026-11-14T01:00:00.000Z'})
            rows.append({'availabilityZone': z, 'spotPrice': str(price), 'timestamp': '2026-11-14T02:00:00.000Z'})
        return {'spotPriceHistorySet': rows, 'nextToken': ''}

    def ec2_GetSpotPlacementScores(self, region, p):
        if not self.scores:
            raise aws_error('UnauthorizedOperation', 'no', 'GetSpotPlacementScores')
        return {'spotPlacementScoreSet': [{'availabilityZoneId': 'eun1-az1', 'score': '2'}, {'availabilityZoneId': 'eun1-az2', 'score': '9'},
                                          {'availabilityZoneId': 'eun1-az3', 'score': '5'}]}

    def ec2_DescribeImages(self, region, p):
        return {'imagesSet': [{'imageId': AMI, 'architecture': 'x86_64', 'rootDeviceName': '/dev/sda1', 'creationDate': '2026-10-28T00:00:00Z',
                               'blockDeviceMapping': [{'deviceName': '/dev/sda1', 'ebs': {'volumeSize': '120'}}]}]}

    def ec2_DescribeSubnets(self, region, p):
        return {'subnetSet': [{'subnetId': 'subnet-0abc1234', 'availabilityZone': p.get('Filter.1.Value.1')}]}

    def match(self, inst, p):
        names = {}
        n = 1
        while 'Filter.%d.Name' % n in p:
            names[p['Filter.%d.Name' % n]] = [p[k] for k in sorted(p) if k.startswith('Filter.%d.Value.' % n)]
            n += 1
        tags = {t['key']: t['value'] for t in inst['tagSet']}
        for name, values in names.items():
            if name.startswith('tag:') and tags.get(name[4:]) not in values:
                return False
            if name == 'instance-state-name' and inst['instanceState']['name'] not in values:
                return False
        return True

    def view(self, instance_id):
        """The instance as DescribeInstances shows it now: states move with the number of reads."""
        inst = self.instances[instance_id]
        n = self.reads[instance_id] = self.reads.get(instance_id, 0) + 1
        if self.states is not None:
            inst['instanceState']['name'] = self.states[min(n, len(self.states)) - 1]
        if self.state_after is not None and n >= self.state_after[0]:
            inst['instanceState']['name'] = self.state_after[1]
            if self.reason:
                inst['stateReason'] = {'code': self.reason[0], 'message': self.reason[1]}
            if self.kill_on_stop:
                self.close()
        elif inst['instanceState']['name'] == 'shutting-down' and instance_id in self.terminated:
            inst['instanceState']['name'] = 'terminated'
        if self.reason and instance_id not in self.terminated and inst['instanceState']['name'] in (
                'shutting-down', 'terminated', 'stopping', 'stopped'):
            inst['stateReason'] = {'code': self.reason[0], 'message': self.reason[1]}
            for sr in self.spot.values():
                if sr['instanceId'] == instance_id and len(self.reason) > 2:
                    sr['state'], sr['status'] = 'closed', {'code': self.reason[2], 'message': 'AWS took the capacity back'}
        return inst

    def ec2_DescribeInstances(self, region, p):
        if 'InstanceId.1' in p:
            instance_id = p['InstanceId.1']
            if instance_id not in self.instances:
                raise aws_error('InvalidInstanceID.NotFound', 'The instance ID does not exist', 'DescribeInstances')
            if self.reads.get(instance_id, 0) < self.not_yet:
                self.reads[instance_id] = self.reads.get(instance_id, 0) + 1
                raise aws_error('InvalidInstanceID.NotFound', 'The instance ID does not exist', 'DescribeInstances')
            return {'reservationSet': [{'instancesSet': [self.view(instance_id)]}]}
        found = [i for i in self.instances.values() if self.match(i, p)]
        return {'reservationSet': [{'instancesSet': found}] if found else ''}

    def ec2_RunInstances(self, region, p):
        self.params = p
        if self.run_errors:
            error = self.run_errors.pop(0)
            if error is not None:
                self.created.append(p)
                raise error
        if self.run_error:
            self.created.append(p)
            raise self.run_error
        self.created.append(p)
        instance_id = 'i-0%015x' % (len(self.created))
        raw = gzip.decompress(base64.b64decode(p['UserData'])).decode()
        files = parse_files(raw)
        self.env = dict(line.split('=', 1) for line in files['/opt/msokc/env'][1].decode().splitlines())
        label = p['TagSpecification.1.Tag.3.Value']
        self.instances[instance_id] = {
            'instanceId': instance_id, 'instanceType': p['InstanceType'], 'instanceState': {'code': '0', 'name': 'pending'},
            'ipAddress': '203.0.113.7', 'instanceLifecycle': 'spot' if 'InstanceMarketOptions.MarketType' in p else '',
            'spotInstanceRequestId': 'sir-0abc%04d' % len(self.created) if 'InstanceMarketOptions.MarketType' in p else '',
            'placement': {'availabilityZone': 'eu-north-1b'}, 'launchTime': '2026-11-14T03:00:00.000Z',
            'tagSet': [{'key': 'Name', 'value': label}, {'key': 'msokc', 'value': '1'}, {'key': 'msokc-label', 'value': label}]}
        self.instances[instance_id]['instanceState']['name'] = 'running' if self.states is None else 'pending'
        self.volumes['vol-0%015x' % len(self.created)] = dict(volumeId='vol-0%015x' % len(self.created), status='in-use',
                                                              tagSet=[{'key': 'msokc-label', 'value': label}], of=instance_id)
        self.enis['eni-0%015x' % len(self.created)] = dict(networkInterfaceId='eni-0%015x' % len(self.created), status='in-use',
                                                           tagSet=[{'key': 'msokc-label', 'value': label}], of=instance_id)
        if self.instances[instance_id]['spotInstanceRequestId']:
            self.spot[self.instances[instance_id]['spotInstanceRequestId']] = dict(
                spotInstanceRequestId=self.instances[instance_id]['spotInstanceRequestId'], state='active',
                status={'code': 'fulfilled', 'message': 'Your Spot request is fulfilled.'}, instanceId=instance_id,
                tagSet=[{'key': 'msokc-label', 'value': label}])
        runner_env = dict(self.env)
        self.runner = vast_runner.VastRunner(runner_env, root=self.root)
        self.runner.update(gpus=self.gpus, ram={'MemTotal': 2000.0}, topo=self.topo)
        if not self.tunnel_dead:
            self.server = batch_runner.make_server(self.runner, self.port, '127.0.0.1')
            threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.runner.update(tunnel='http://127.0.0.1:%d' % self.port)
        job_env = dict(PATH=os.environ.get('PATH', ''), HOME=os.environ.get('HOME', '/root'), **runner_env)
        vast_runner.take_env(job_env)
        threading.Thread(target=self.runner.start, args=(runner_env, job_env), daemon=True).start()
        if self.lost_reply:
            raise RuntimeError('AWS request failed (timeout) for RunInstances; credentials and reply withheld')
        return {'instancesSet': [{'instanceId': instance_id, 'instanceState': {'name': 'pending'}}]}

    def ec2_TerminateInstances(self, region, p):
        instance_id = p['InstanceId.1']
        if instance_id not in self.instances:
            raise aws_error('InvalidInstanceID.NotFound', 'gone', 'TerminateInstances')
        self.terminated.append(instance_id)
        if not self.keep:
            self.instances[instance_id]['instanceState']['name'] = 'shutting-down'
            self.states = None
            self.state_after = None
            for vid, v in list(self.volumes.items()):
                if v['of'] == instance_id:
                    if self.keep_volumes:
                        v['status'] = 'available'
                    else:
                        del self.volumes[vid]
            for eid, e in list(self.enis.items()):
                if e['of'] == instance_id:
                    del self.enis[eid]
            for s in self.spot.values():
                if s['instanceId'] == instance_id and not self.spot_stays_open:
                    s['state'], s['status'] = 'closed', {'code': 'instance-terminated-by-user', 'message': 'done'}
            self.close()
        return {'instancesSet': [{'instanceId': instance_id}]}

    def ec2_DescribeSpotInstanceRequests(self, region, p):
        out = []
        for s in self.spot.values():
            if p.get('Filter.1.Name') == 'instance-id' and s['instanceId'] != p.get('Filter.1.Value.1'):
                continue
            if p.get('Filter.1.Name') == 'spot-instance-request-id' and s['spotInstanceRequestId'] != p.get('Filter.1.Value.1'):
                continue
            if p.get('Filter.1.Name', '').startswith('tag:') and s['tagSet'][0]['value'] != p.get('Filter.1.Value.1'):
                continue
            out.append(s)
        return {'spotInstanceRequestSet': out}

    def ec2_CancelSpotInstanceRequests(self, region, p):
        for k, v in p.items():
            if k.startswith('SpotInstanceRequestId.'):
                self.cancelled.append(v)
                self.spot[v]['state'] = 'cancelled'
        return {}

    def ec2_DescribeVolumes(self, region, p):
        label = p.get('Filter.1.Value.1')
        return {'volumeSet': [v for v in self.volumes.values() if v['tagSet'][0]['value'] == label or p.get('Filter.1.Value.1') == '1']
                or ''}

    def ec2_DeleteVolume(self, region, p):
        if self.undeletable_volumes:
            raise aws_error('VolumeInUse', 'in use', 'DeleteVolume')
        self.deleted_volumes.append(p['VolumeId'])
        self.volumes.pop(p['VolumeId'], None)
        return {}

    def ec2_DescribeNetworkInterfaces(self, region, p):
        return {'networkInterfaceSet': [e for e in self.enis.values()] or ''}

    def ec2_DeleteNetworkInterface(self, region, p):
        self.enis.pop(p['NetworkInterfaceId'], None)
        return {}

    def ec2_GetConsoleOutput(self, region, p):
        text = 'Linux version 6.8.0-aws\r\nMSOKC-BOOT 03:01:02 start\r\n' + 'noise\r\n' * 5
        if self.runner is not None:
            url = self.runner.tunnel
            text += 'MSOKC-START\r\nMSOKC-TUNNEL %s %s\r\n' % (url, vast_runner.tag(self.runner.secret, url))
            if self.notice_after is not None and self.reads.get(p['InstanceId'], 0) >= self.notice_after:
                text += 'MSOKC-SPOT-NOTICE {"action":"terminate","time":"2026-11-14T03:30:00Z"}\r\n'
            if self.runner.state in batch_runner.TERMINAL:
                text += '\r\n'.join(vast_runner.result_lines(self.runner, self.runner.secret)) + '\r\n'
        return {'instanceId': p['InstanceId'], 'timestamp': '2026-11-14T03:05:00.000Z',
                'output': base64.b64encode(text.encode()).decode()}

    def close(self):
        if self.runner is not None:
            self.runner.kill_job(grace=1)
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
            self.server = None


class FlowBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.tmp.cleanup)
        self.repo = make_repo(Path(self.tmp.name, 'repo'))
        self.out = Path(self.tmp.name, 'results')
        self.jobs = Path(self.tmp.name, 'jobs')
        aws_pod.TRACE['on'] = False
        for table in (aws_pod.API_ERRORS, aws_pod.BORN, aws_pod.NOTICE, aws_pod.CONSOLE, aws_pod.FAILED, aws_pod.RAN_AT):
            table.clear()
        aws_pod.RAN.clear()
        aws_pod.SEEN.clear()
        batch_pod.SECRETS[:] = []
        env = mock.patch.dict(os.environ, {'MSOKC_JOBS_HOME': str(self.jobs)})
        env.start()
        self.addCleanup(env.stop)

    def launch(self, fake, *extra, env=None, argv=None, arm=None, patches=None, feed=None, session=False):
        stdout, stderr = io.StringIO(), io.StringIO()
        base = dict(ENV, MSOKC_JOBS_HOME=str(self.jobs))
        if session:
            base['AWS_SESSION_TOKEN'] = SESSION
        base.update(env or {})
        arm = arm or (lambda *a, **k: fake.guard)
        feed = feed if feed is not None else aws_pod.spot_feed(opener=FakeOpener(json.dumps(FEED).encode()))
        with mock.patch.object(aws_pod, 'call', fake.call), mock.patch.object(aws_pod, 'arm_guard', arm), \
                mock.patch.object(aws_pod, 'spot_feed', lambda: feed), \
                mock.patch.object(aws_pod, 'guard_pids', lambda i: []), mock.patch.object(aws_pod, 'REPO', self.repo), \
                mock.patch.multiple(pod_shared, SYNC_MIN_AGE=(patches or {}).get('SYNC_MIN_AGE', pod_shared.SYNC_MIN_AGE),
                                    SYNC_MIN_EVERY=(patches or {}).get('SYNC_MIN_EVERY', pod_shared.SYNC_MIN_EVERY)), \
                mock.patch.object(vast_pod, 'TUNNEL_FORM', vast_pod.re.compile(r'http://127\.0\.0\.1:\d+\Z')), \
                mock.patch.multiple(aws_pod, POLL_SECONDS=0.05, API_EVERY=0.2, LOG_EVERY=0.1, GONE_EVERY=0.05, GONE_LIMIT=1,
                                    RECHECK_SECONDS=0, LOST_LIMIT=1,
                                    **{k: v for k, v in (patches or {}).items() if k not in ('SYNC_MIN_AGE', 'SYNC_MIN_EVERY')}), \
                mock.patch.object(aws_pod.time, 'sleep', lambda s: REAL_SLEEP(min(s, 0.05))), \
                mock.patch.dict(os.environ, base), contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            try:
                code = aws_pod.main(argv or ['run', '--minutes', '10', '--out', str(self.out), '--region', 'eu-north-1', '--cmd',
                                             'true', *extra])
            finally:
                fake.close()
        return code, stdout.getvalue() + stderr.getvalue()

    def summary(self):
        return json.loads((self.out / 'batch_vast' / 'summary.json').read_text())

    def non_get(self, fake):
        return [c for c in fake.calls if not c[1].startswith(('Describe', 'Get', 'List'))]

    def assert_clean(self, fake, printed, *values):
        secret = fake.env['MSOKC_SECRET']
        for value in (secret, SECRET_KEY, HF, SESSION) + values:
            self.assertNotIn(value, printed)
            for path in self.out.rglob('*'):
                if path.is_file():
                    self.assertNotIn(value.encode(), path.read_bytes(), path)


def argv(cmd, out, *extra, minutes='10', region='eu-north-1'):
    return ['run', '--minutes', minutes, '--out', str(out), '--region', region, '--cmd', cmd, *extra]


class PlaceTests(FlowBase):
    def setUp(self):
        super().setUp()
        patch = mock.patch.dict(os.environ, ENV)
        patch.start()
        self.addCleanup(patch.stop)
        self.feed = aws_pod.spot_feed(opener=FakeOpener(json.dumps(FEED).encode()))

    def fake(self, **k):
        return FakeAws(str(Path(self.tmp.name, 'pod')), **k)

    def places(self, fake, **k):
        with mock.patch.object(aws_pod, 'call', fake.call):
            return aws_pod.choose_places('p5en.48xlarge', self.feed, **k)

    def test_quota_is_found_by_name_and_by_code_and_the_numbers_are_checked(self):
        fake = self.fake()
        with mock.patch.object(aws_pod, 'call', fake.call):
            quotas = aws_pod.service_quotas('eu-north-1')
            self.assertEqual(aws_pod.pick_quota(quotas, 'p-spot')['code'], 'L-7212CCBC')
            self.assertEqual(aws_pod.pick_quota(quotas, 'p-on-demand')['value'], 0.0)
            self.assertEqual(aws_pod.pick_quota(quotas, 'g-spot')['value'], 8.0)
            notes, problems = aws_pod.quota_notes('eu-north-1', 192, True)
            self.assertEqual(problems, [])
            self.assertIn('L-7212CCBC "All P Spot Instance Requests"', notes[0])
            self.assertIn('384 vCPU applied, the job needs 192', notes[0])
            low = self.fake(quota=96)
        with mock.patch.object(aws_pod, 'call', low.call):
            notes, problems = aws_pod.quota_notes('eu-north-1', 192, True)
            self.assertIn('is 96 vCPU, the job needs 192', problems[0])
            notes, problems = aws_pod.quota_notes('eu-north-1', 192, False)
            self.assertIn('is 0 vCPU', problems[0])  # the on-demand P quota

    def test_a_quota_is_found_by_its_code_when_its_name_changed(self):
        quotas = [{'QuotaName': 'All P5 Spot Instance Requests', 'QuotaCode': 'L-C4BD4855', 'Value': 192, 'Adjustable': True}]
        self.assertEqual(aws_pod.pick_quota(quotas, 'p-spot')['value'], 192)
        quotas = [{'QuotaName': 'Something renamed', 'QuotaCode': 'L-7212CCBC', 'Value': 8, 'Adjustable': True}]
        self.assertEqual(aws_pod.pick_quota(quotas, 'p-spot')['value'], 8)

    def test_the_iam_policy_in_the_note_covers_every_action_the_tool_calls(self):
        policy_path = GPU.parents[1] / 'research' / '2026-11-14' / 'aws-iam-policy.json'
        if not policy_path.exists():
            self.skipTest('the policy file is not in this checkout')
        policy = json.loads(policy_path.read_text())
        allowed = {a for st in policy['Statement'] if st['Effect'] == 'Allow'
                   for a in ([st['Action']] if isinstance(st['Action'], str) else st['Action'])}
        source = (GPU / 'aws_pod.py').read_text()
        used = {'ec2:' + m for m in re.findall(r"\bec2\([^,()]+,\s*'([A-Za-z]+)'", source)}
        used |= {'ec2:' + m for m in re.findall(r"\bec2_([A-Za-z]+)\b", source)}
        used |= {'%s:%s' % (svc, act) for svc, act in re.findall(r"call\('(ssm|servicequotas|sts)',\s*[^,]+,\s*'([A-Za-z]+)'", source)}
        used -= {'ec2:Describe', 'ec2:Get'}
        self.assertIn('ec2:RunInstances', used)
        self.assertIn('ec2:GetConsoleOutput', used)
        self.assertIn('ssm:GetParameter', used)
        self.assertIn('servicequotas:ListServiceQuotas', used)
        self.assertIn('sts:DecodeAuthorizationMessage', used)
        self.assertEqual(sorted(used - allowed), [])
        for st in policy['Statement']:
            if st['Effect'] == 'Allow' and st.get('Resource') == '*' and any(a.startswith(('ec2:Terminate', 'ec2:Delete')) for a in ([st['Action']] if isinstance(st['Action'], str) else st['Action'])):
                self.assertEqual(st['Condition']['StringEquals']['aws:ResourceTag/msokc'], '1')

    def test_a_quota_that_is_not_found_is_said_with_the_names_that_look_right(self):
        with mock.patch.object(aws_pod, 'call', lambda *a, **k: {'Quotas': [
                {'QuotaName': 'All P6 Spot Instance Requests Elsewhere', 'QuotaCode': 'L-X', 'Value': 1}]}):
            notes, problems = aws_pod.quota_notes('eu-north-1', 192, True)
        self.assertEqual(problems, [])
        self.assertIn('not found by name or code', notes[0])

    def test_zones_are_ranked_by_price_with_low_placement_scores_last(self):
        places, notes = self.places(self.fake(), region='eu-north-1')
        self.assertEqual([(z, p, sc) for _, z, p, sc in places],
                         [('eu-north-1b', 6.8, 9), ('eu-north-1c', 9.5, 5), ('eu-north-1a', 7.1, 2)])
        self.assertTrue(any('384 vCPU applied' in n for n in notes))

    def test_a_zone_option_picks_one_zone(self):
        places, _ = self.places(self.fake(), region='eu-north-1', zone='eu-north-1c')
        self.assertEqual([z for _, z, _, _ in places], ['eu-north-1c'])

    def test_without_a_region_the_cheapest_regions_of_the_feed_are_looked_at(self):
        fake = self.fake()
        places, notes = self.places(fake, regions_tried=2)
        self.assertTrue(places)
        regions = {r for r, _, _, _ in places}
        self.assertLessEqual(len(regions), 2)
        self.assertIn('eu-north-1', regions)

    def test_a_region_with_too_little_quota_is_skipped_and_named(self):
        places, notes = self.places(self.fake(quota=96), region='eu-north-1')
        self.assertEqual(places, [])
        self.assertTrue(any('skipped' in n and 'is 96 vCPU' in n for n in notes), notes)

    def test_a_score_that_cannot_be_read_is_a_note_not_a_refusal(self):
        places, notes = self.places(self.fake(scores=False), region='eu-north-1')
        self.assertEqual([z for _, z, _, _ in places], ['eu-north-1b', 'eu-north-1a', 'eu-north-1c'])
        self.assertTrue(any('placement score not read' in n for n in notes))

    def test_an_opt_in_region_is_left_out_and_named_with_a_key_and_without(self):
        feed = dict(self.feed)
        feed[('p5en.48xlarge', 'eu-south-2')] = 1.0  # the cheapest of all, but a region the account has not enabled
        feed[('p5en.48xlarge', 'ap-southeast-3')] = 0.5
        with mock.patch.object(aws_pod, 'call', self.fake().call):
            places, notes = aws_pod.choose_places('p5en.48xlarge', feed, regions_tried=3)
        self.assertNotIn('eu-south-2', {r for r, _, _, _ in places})
        self.assertTrue(any(n.startswith('eu-south-2: not enabled') for n in notes), notes)
        with mock.patch.object(aws_pod, 'call', self.fake().call):
            places, notes = aws_pod.choose_places('p5en.48xlarge', feed, region='eu-south-2')
        self.assertEqual(places, [])
        with mock.patch.dict(os.environ, {'AWS_ACCESS_KEY_ID': '', 'AWS_SECRET_ACCESS_KEY': ''}):
            places, notes = aws_pod.choose_places('p5en.48xlarge', feed, regions_tried=3)
        self.assertEqual([r for r, _, _, _ in places], ['eu-north-1', 'ca-central-1'])
        self.assertTrue(any('ap-southeast-3: opt-in region' in n for n in notes))

    def test_when_the_enabled_list_cannot_be_read_the_static_opt_in_list_stands(self):
        fake = self.fake()
        fake.ec2_DescribeRegions = lambda r, p: (_ for _ in ()).throw(aws_error('UnauthorizedOperation', 'x', 'DescribeRegions'))
        feed = dict(self.feed)
        feed[('p5en.48xlarge', 'eu-south-2')] = 1.0
        with mock.patch.object(aws_pod, 'call', fake.call):
            places, notes = aws_pod.choose_places('p5en.48xlarge', feed, regions_tried=1)
        self.assertEqual({r for r, _, _, _ in places}, {'eu-north-1'})

    def test_with_no_key_only_the_feed_is_used(self):
        with mock.patch.dict(os.environ, {'AWS_ACCESS_KEY_ID': '', 'AWS_SECRET_ACCESS_KEY': ''}):
            places, notes = aws_pod.choose_places('p5en.48xlarge', self.feed, regions_tried=2)
        self.assertEqual([(r, z) for r, z, _, _ in places], [('eu-north-1', None), ('ca-central-1', None)])
        self.assertTrue(any('no credential' in n for n in notes), notes)

    def test_the_score_call_names_three_types(self):
        self.assertEqual(aws_pod.score_family('p5en.48xlarge')[0], 'p5en.48xlarge')
        self.assertEqual(len(set(aws_pod.score_family('p5en.48xlarge'))), 3)
        self.assertEqual(len(set(aws_pod.score_family('g5.xlarge'))), 3)

    def test_the_ami_comes_from_the_public_parameter_then_by_name_and_an_override_wins(self):
        fake = self.fake()
        with mock.patch.object(aws_pod, 'call', fake.call):
            self.assertEqual(aws_pod.find_ami('eu-north-1'), (AMI, '/dev/sda1', 120))
            self.assertIn(('ssm', 'GetParameter'), fake.calls)
            self.assertEqual(aws_pod.find_ami('eu-north-1', 'ami-0aaaaaaaaaaaaaaaa')[0], 'ami-0aaaaaaaaaaaaaaaa')
        fallback = self.fake(ami_param_fails=True)
        with mock.patch.object(aws_pod, 'call', fallback.call):
            self.assertEqual(aws_pod.find_ami('eu-north-1')[0], AMI)
        with mock.patch.object(aws_pod, 'call', fake.call), self.assertRaises(batch_pod.Refused):
            aws_pod.find_ami('eu-north-1', 'not-an-ami')

    def test_a_non_x86_ami_and_a_missing_subnet_are_refused(self):
        fake = self.fake()
        fake.ec2_DescribeImages = lambda r, p: {'imagesSet': [{'imageId': AMI, 'architecture': 'arm64', 'rootDeviceName': '/dev/sda1'}]}
        with mock.patch.object(aws_pod, 'call', fake.call), self.assertRaises(batch_pod.Refused):
            aws_pod.find_ami('eu-north-1')
        fake.ec2_DescribeSubnets = lambda r, p: {'subnetSet': ''}
        with mock.patch.object(aws_pod, 'call', fake.call), self.assertRaises(batch_pod.Refused) as caught:
            aws_pod.default_subnet('eu-north-1', 'eu-north-1a')
        self.assertIn('--subnet-id', str(caught.exception))


class StateTests(FlowBase):
    def setUp(self):
        super().setUp()
        patch = mock.patch.dict(os.environ, ENV)
        patch.start()
        self.addCleanup(patch.stop)
        self.fake = FakeAws(str(Path(self.tmp.name, 'pod')))
        self.iid = 'i-0000000000000001'
        self.fake.instances[self.iid] = {'instanceId': self.iid, 'instanceType': 'p5en.48xlarge', 'instanceState': {'name': 'pending'},
                                         'tagSet': [], 'placement': {'availabilityZone': 'eu-north-1b'},
                                         'spotInstanceRequestId': 'sir-0abc0001'}
        self.fake.spot['sir-0abc0001'] = {'spotInstanceRequestId': 'sir-0abc0001', 'state': 'closed', 'instanceId': self.iid,
                                          'status': {'code': 'instance-terminated-no-capacity', 'message': 'capacity management'},
                                          'tagSet': []}
        aws_pod.mark_created(self.iid)
        patch = mock.patch.object(aws_pod, 'call', self.fake.call)
        patch.start()
        self.addCleanup(patch.stop)

    def test_pending_is_start_up_not_failure(self):
        for _ in range(3):
            self.assertEqual(aws_pod.check_alive('eu-north-1', self.iid)['state'], 'pending')
        self.fake.instances[self.iid]['instanceState']['name'] = 'running'
        self.assertEqual(aws_pod.check_alive('eu-north-1', self.iid)['state'], 'running')
        self.assertIn(self.iid, aws_pod.RAN)

    def test_a_new_instance_that_does_not_show_yet_is_not_there_yet_not_gone(self):
        del self.fake.instances[self.iid]
        self.assertIsNone(aws_pod.check_alive('eu-north-1', self.iid))
        with mock.patch.object(aws_pod, 'START_STATE_LIMIT', -1), self.assertRaises(RuntimeError) as caught:
            aws_pod.check_alive('eu-north-1', self.iid)
        self.assertIn('no longer shows', str(caught.exception))

    def test_terminated_before_running_carries_the_reason_and_the_spot_request_status(self):
        self.fake.instances[self.iid]['instanceState']['name'] = 'terminated'
        self.fake.instances[self.iid]['stateReason'] = {'code': 'Server.InsufficientInstanceCapacity', 'message': 'no Spot capacity'}
        with self.assertRaises(RuntimeError) as caught:
            aws_pod.check_alive('eu-north-1', self.iid)
        text = str(caught.exception)
        self.assertNotIsInstance(caught.exception, aws_pod.VMStopped)
        self.assertIn('went to terminated before it ran', text)
        self.assertIn('Server.InsufficientInstanceCapacity: no Spot capacity', text)
        self.assertIn('instance-terminated-no-capacity', text)
        self.assertIn(self.iid, aws_pod.FAILED)

    def test_a_stop_after_running_is_vmstopped_with_its_reason(self):
        self.fake.instances[self.iid]['instanceState']['name'] = 'running'
        aws_pod.check_alive('eu-north-1', self.iid)
        self.fake.instances[self.iid]['instanceState']['name'] = 'shutting-down'
        self.fake.instances[self.iid]['stateReason'] = {'code': 'Server.SpotInstanceTermination', 'message': 'Spot instance termination'}
        with self.assertRaises(aws_pod.VMStopped) as caught:
            aws_pod.check_alive('eu-north-1', self.iid)
        self.assertIn('Server.SpotInstanceTermination', str(caught.exception))
        self.assertIsInstance(caught.exception, pod_shared.VMStopped)

    def test_no_reason_is_said_when_aws_gives_none(self):
        self.fake.instances[self.iid]['instanceState']['name'] = 'terminated'
        self.fake.spot.clear()
        with self.assertRaises(RuntimeError) as caught:
            aws_pod.check_alive('eu-north-1', self.iid)
        self.assertIn('AWS gave no reason', str(caught.exception))

    def test_pending_for_too_long_is_a_failed_start(self):
        with mock.patch.object(aws_pod, 'START_STATE_LIMIT', -1), self.assertRaises(RuntimeError) as caught:
            aws_pod.check_alive('eu-north-1', self.iid)
        self.assertIn('did not reach running', str(caught.exception))

    def test_five_failed_reads_in_a_row_raise_and_one_good_read_resets(self):
        with mock.patch.object(aws_pod, 'instance', mock.Mock(side_effect=RuntimeError('boom'))):
            for _ in range(4):
                self.assertIsNone(aws_pod.check_alive('eu-north-1', self.iid))
            with self.assertRaises(RuntimeError) as caught:
                aws_pod.check_alive('eu-north-1', self.iid)
        self.assertIn('failed five times', str(caught.exception))

    def test_the_console_is_decoded_cleaned_and_a_notice_is_noted(self):
        self.fake.runner = None
        text = aws_pod.console_text('eu-north-1', self.iid)
        self.assertNotIn('\r', text)
        self.assertIn('MSOKC-BOOT 03:01:02 start', text)
        self.assertEqual(aws_pod.CONSOLE[self.iid]['stamp'], '2026-11-14T03:05:00.000Z')
        self.assertTrue(aws_pod.CONSOLE[self.iid]['latest'])
        self.assertNotIn(self.iid, aws_pod.NOTICE)
        self.fake.ec2_GetConsoleOutput = lambda r, p: {'output': base64.b64encode(b'x\nMSOKC-SPOT-NOTICE {}\n').decode()}
        aws_pod.console_text('eu-north-1', self.iid)
        self.assertIn(self.iid, aws_pod.NOTICE)

    def test_the_console_falls_back_without_latest_and_an_unknown_instance_is_empty(self):
        asked = []

        def console(region, p):
            asked.append(dict(p))
            if 'Latest' in p:
                raise aws_error('InvalidParameterValue', 'Latest is not supported', 'GetConsoleOutput')
            return {'output': base64.b64encode(b'older output').decode()}
        self.fake.ec2_GetConsoleOutput = console
        self.assertEqual(aws_pod.console_text('eu-north-1', self.iid), 'older output')
        self.assertEqual(['Latest' in p for p in asked], [True, False])
        self.fake.ec2_GetConsoleOutput = lambda r, p: (_ for _ in ()).throw(aws_error('InvalidInstanceID.NotFound', 'x', 'GetConsoleOutput'))
        self.assertEqual(aws_pod.console_text('eu-north-1', self.iid), '')

    def test_an_empty_console_is_empty_text(self):
        self.fake.ec2_GetConsoleOutput = lambda r, p: {'instanceId': p['InstanceId'], 'output': '', 'timestamp': 't'}
        self.assertEqual(aws_pod.console_text('eu-north-1', self.iid), '')


class FlowTests(FlowBase):
    def fake(self, **k):
        return FakeAws(str(Path(self.tmp.name, 'pod')), **k)

    def test_run_end_to_end_with_eight_gpus(self):
        fake = self.fake()
        command = 'mkdir -p "$JOB_OUT/sub" && printf hello > "$JOB_OUT/sub/r.txt" && cp serving/bench/a.py "$JOB_OUT/"'
        code, printed = self.launch(fake, argv=argv(command, self.out, '--path', 'serving/bench', '--purpose', 'smoke'), session=True)
        self.assertEqual(code, 0, printed)
        self.assertEqual((self.out / 'sub' / 'r.txt').read_text(), 'hello')
        self.assertEqual((self.out / 'a.py').read_text(), 'print("bench")\n')
        summary = self.summary()
        self.assertTrue(summary['destroy_verified'])
        self.assertEqual(summary['via'], 'tunnel')
        iid = 'i-0000000000000001'
        self.assertEqual(fake.terminated[:1], [iid])
        self.assertEqual((fake.volumes, fake.enis), ({}, {}))
        self.assertTrue(fake.guard.terminated)
        self.assertEqual(job_record.ids('aws'), [])
        self.assertRegex(summary['spend_line'], r'^\| \d\d:\d\d-\d\d:\d\d \| aws i-0000000000000001 \| 8× H200 \(p5en\.48xlarge\) spot, '
                                                r'\$\d+\.\d\d/h \(AWS, eu-north-1 eu-north-1b\) \| [\d.]+ \| about \$[\d.]+ \| smoke \| done \(exit 0\); '
                                                r'delete verified \|$')
        # the cheapest zone with a good score went first; the zone's subnet; the cap is AWS's too
        p = fake.created[0]
        self.assertEqual(p['InstanceType'], 'p5en.48xlarge')
        self.assertEqual(p['ImageId'], AMI)
        self.assertEqual(p['NetworkInterface.1.SubnetId'], 'subnet-0abc1234')
        self.assertLess(float(p['InstanceMarketOptions.SpotOptions.MaxPrice']), 12.0)
        self.assertEqual(p['BlockDeviceMapping.1.Ebs.VolumeSize'], '150')
        # the key, the session token, the job secret and the Hugging Face token stay out of everything printed or saved
        self.assertEqual(fake.env['HF_TOKEN'], HF)
        self.assert_clean(fake, printed)
        self.assertNotIn('DescribeSpotPriceHistory', json.dumps(self.non_get(fake)))
        self.assertEqual([c[1] for c in self.non_get(fake)][:1], ['RunInstances'])

    def test_the_job_sees_the_hf_token_and_no_aws_variable(self):
        fake = self.fake()
        code, printed = self.launch(fake, argv=argv('printf "%s" "$HF_TOKEN" > "$JOB_OUT/t.txt"; env | grep -c "^AWS_" > "$JOB_OUT/n.txt"; true',
                                                    self.out))
        self.assertEqual(code, 0, printed)
        self.assertEqual((self.out / 't.txt').read_text(), HF)
        self.assertEqual((self.out / 'n.txt').read_text().strip(), '0')

    def test_pending_then_running_is_not_a_loss_and_a_slow_record_is_waited_for(self):
        fake = self.fake(states=['pending', 'pending', 'running'], not_yet=2)
        code, printed = self.launch(fake, argv=argv('echo ok > "$JOB_OUT/o.txt"', self.out))
        self.assertEqual(code, 0, printed)
        self.assertEqual(fake.instances['i-0000000000000001']['instanceState']['name'], 'terminated')

    def test_a_capacity_refusal_tries_the_next_zone(self):
        fake = self.fake(run_errors=[aws_error('InsufficientInstanceCapacity', 'We currently do not have sufficient p5en.48xlarge '
                                                                             'capacity in the Availability Zone you requested'), None])
        code, printed = self.launch(fake, argv=argv('true', self.out))
        self.assertEqual(code, 0, printed)
        self.assertEqual(len(fake.created), 2)
        self.assertNotEqual(fake.created[0]['ClientToken'], fake.created[1]['ClientToken'])
        self.assertIn('RunInstances refused in eu-north-1 (eu-north-1b)', printed)
        self.assertIn('InsufficientInstanceCapacity', printed)
        self.assertIn('AWS has no capacity for this type', printed)
        self.assertIn('RunInstances p5en.48xlarge in eu-north-1 (eu-north-1c)', printed)

    def test_every_zone_refused_ends_with_exit_4_a_clear_line_and_a_saved_reply(self):
        error = aws_error('InsufficientInstanceCapacity', 'no capacity %s' % SECRET_KEY)
        fake = self.fake(run_errors=[error, error, error])
        code, printed = self.launch(fake, argv=argv('true', self.out))
        self.assertEqual(code, 4, printed)
        self.assertIn('AWS created no instance', printed)
        saved = json.loads((self.out / 'batch_vast' / 'failed_start.json').read_text())
        self.assertEqual((saved['code'], saved['action'], saved['region']), ('InsufficientInstanceCapacity', 'RunInstances', 'eu-north-1'))
        self.assertEqual(saved['request_id'], 'req-1')
        self.assertNotIn(SECRET_KEY, json.dumps(saved))
        self.assertNotIn('UserData', json.dumps(saved))
        self.assertEqual(fake.terminated, [])
        self.assertEqual(len(fake.created), 3)

    def test_a_quota_error_names_the_quota(self):
        fake = self.fake(run_error=aws_error('MaxSpotInstanceCountExceeded', 'Max spot instance count exceeded'))
        code, printed = self.launch(fake, argv=argv('true', self.out))
        self.assertEqual(code, 4, printed)
        self.assertIn('All P Spot Instance Requests', printed)
        self.assertIn('MaxSpotInstanceCountExceeded', printed)
        self.assertEqual(len(fake.created), 1)  # not a capacity error: the next zone would fail the same way

    def test_a_missing_permission_is_decoded_in_the_run(self):
        fake = self.fake(run_error=aws_error('UnauthorizedOperation', 'You are not authorized. Encoded authorization failure message: AbCd'))
        code, printed = self.launch(fake, argv=argv('true', self.out))
        self.assertEqual(code, 4, printed)
        self.assertIn('UnauthorizedOperation', printed)
        self.assertIn('decoded: {"action":"ec2:RunInstances"', printed)

    def test_a_lost_reply_finds_the_instance_by_tag_and_terminates_it(self):
        fake = self.fake(lost_reply=True)
        code, printed = self.launch(fake, argv=argv('true', self.out))
        self.assertEqual(code, 1, printed)
        self.assertIn('launch reply was unclear', printed)
        self.assertEqual(fake.terminated, ['i-0000000000000001'])
        self.assertEqual((fake.volumes, fake.enis), ({}, {}))

    def test_terminated_before_running_says_why_saves_it_and_still_verifies_the_delete(self):
        fake = self.fake(states=['pending', 'terminated'], reason=('Server.InsufficientInstanceCapacity', 'no Spot capacity', 'capacity-not-available'))
        code, printed = self.launch(fake, argv=argv('true', self.out))
        self.assertEqual(code, 1, printed)
        self.assertIn('went to terminated before it ran', printed)
        self.assertIn('Server.InsufficientInstanceCapacity: no Spot capacity', printed)
        self.assertIn('capacity-not-available', printed)
        saved = json.loads((self.out / 'batch_vast' / 'failed_operation.json').read_text())
        self.assertIn('state_reason', saved)
        self.assertTrue(self.summary()['destroy_verified'])

    def test_dry_run_creates_nothing_prints_every_call_and_no_secret(self):
        fake = self.fake()
        code, printed = self.launch(fake, argv=argv('true', self.out, '--dry-run'))
        self.assertEqual(code, 0, printed)
        self.assertEqual(self.non_get(fake), [])
        self.assertFalse(self.out.exists())
        self.assertNotIn(HF, printed)
        self.assertNotIn(SECRET_KEY, printed)
        self.assertIn('HF_TOKEN=<hidden, %d chars>' % len(HF), printed)
        self.assertIn('Action=RunInstances', printed)
        self.assertIn('"InstanceInitiatedShutdownBehavior": "terminate"', printed)
        self.assertIn('"InstanceMarketOptions.SpotOptions.MaxPrice"', printed)
        self.assertIn('readable by the account owner', printed)
        self.assertEqual(job_record.ids('aws'), [])

    def test_dry_run_with_no_key_works_from_the_feed_alone(self):
        fake = self.fake()
        code, printed = self.launch(fake, argv=argv('true', self.out, '--dry-run'), env={'AWS_ACCESS_KEY_ID': '', 'AWS_SECRET_ACCESS_KEY': ''})
        self.assertEqual(code, 0, printed)
        self.assertEqual(fake.calls, [])
        self.assertIn('no credential', printed)
        self.assertIn('(no key set)', printed)

    def test_dry_run_with_the_container_placeholder_key_is_still_a_dry_run(self):
        fake = self.fake()
        code, printed = self.launch(fake, argv=argv('true', self.out, '--dry-run'), env={'AWS_ACCESS_KEY_ID': 'x' * 14, 'AWS_SECRET_ACCESS_KEY': 'y' * 14})
        self.assertEqual(code, 0, printed)
        self.assertEqual(fake.calls, [])

    def test_a_run_without_a_key_is_refused_by_name(self):
        fake = self.fake()
        code, printed = self.launch(fake, argv=argv('true', self.out), env={'AWS_ACCESS_KEY_ID': '', 'AWS_SECRET_ACCESS_KEY': ''})
        self.assertEqual(code, 2, printed)
        self.assertIn('AWS_ACCESS_KEY_ID', printed)
        self.assertEqual(fake.calls, [])

    def test_max_price_and_max_cost_refuse_before_any_create(self):
        fake = self.fake()
        code, printed = self.launch(fake, argv=argv('true', self.out, '--max-price', '5'))
        self.assertEqual(code, 2, printed)
        self.assertIn('above the cap', printed)
        self.assertEqual(self.non_get(fake), [])
        code, printed = self.launch(self.fake(), argv=argv('true', Path(self.tmp.name, 'r2'), '--max-cost', '1'))
        self.assertEqual(code, 2, printed)
        self.assertIn('above --max-cost $1.00', printed)

    def test_max_cost_counts_the_whole_life_and_the_cap_not_the_price_now(self):
        fake = self.fake()
        code, printed = self.launch(fake, argv=argv('true', self.out, '--dry-run', '--max-price', '12', '--minutes', '240'), patches=None)
        self.assertEqual(code, 2, printed)  # 12 $/h for 243 minutes is $48.6: above the default $20
        self.assertIn('REFUSED in a real run', printed)

    def test_a_zone_above_the_cap_is_skipped_for_the_next(self):
        fake = self.fake(zone_prices={'eu-north-1a': 6.80, 'eu-north-1b': 11.90, 'eu-north-1c': 30.0}, run_errors=[aws_error('InsufficientInstanceCapacity'), None])
        code, printed = self.launch(fake, argv=argv('true', self.out, '--max-price', '12'))
        self.assertEqual(code, 0, printed)
        self.assertIn('left out 1 place(s) above the cap', printed)
        self.assertEqual(len(fake.created), 2)  # zone b ($11.90, score 9) refused, then zone a ($6.80, score 2)

    def test_the_hf_token_can_be_required(self):
        code, printed = self.launch(self.fake(), argv=argv('true', self.out, '--require-hf-token'), env={'HF_TOKEN': ''})
        self.assertEqual(code, 2, printed)
        self.assertIn('HF_TOKEN', printed)

    def test_user_data_over_the_limit_refuses_before_any_call(self):
        fake = self.fake()
        with mock.patch.object(aws_pod, 'USERDATA_LIMIT', 5000):
            code, printed = self.launch(fake, argv=argv('true', self.out))
        self.assertEqual(code, 2, printed)
        self.assertIn('accepts at most 5000', printed)
        self.assertEqual(fake.calls, [])

    def test_a_bundle_holding_a_credential_is_refused(self):
        (self.repo / 'serving' / 'bench' / 'leak.txt').write_text('key %s\n' % SECRET_KEY)
        subprocess.run(['git', '-C', str(self.repo), 'add', '-A'], capture_output=True)
        code, printed = self.launch(self.fake(), argv=argv('true', self.out, '--path', 'serving/bench/leak.txt'))
        self.assertEqual(code, 2, printed)
        self.assertIn('holds a credential', printed)

    def test_an_uploaded_file_reaches_the_job(self):
        fake = self.fake()
        code, printed = self.launch(fake, argv=argv('cp serving/bench/a.py "$JOB_OUT/up.py"', self.out, '--upload', 'serving/bench/a.py'))
        self.assertEqual(code, 0, printed)
        self.assertEqual((self.out / 'up.py').read_text(), 'print("bench")\n')

    def test_results_come_from_the_console_when_the_tunnel_breaks(self):
        fake = self.fake()
        original = fake.ec2_RunInstances

        def create(region, p):
            reply = original(region, p)
            threading.Thread(target=lambda: (REAL_SLEEP(0.6), fake.server and fake.server.shutdown()), daemon=True).start()
            return reply
        fake.ec2_RunInstances = create
        code, printed = self.launch(fake, argv=argv('printf small > "$JOB_OUT/s.txt"', self.out))
        self.assertIn(code, (0, 1), printed)
        self.assertEqual((self.out / 's.txt').read_text(), 'small')
        self.assertEqual(fake.instances['i-0000000000000001']['instanceState']['name'], 'terminated')

    def test_the_trace_flag_switches_the_trace_on_for_a_command(self):
        fake = self.fake()
        seen = []
        original = aws_pod.cmd_status

        def spy(a):
            seen.append(aws_pod.TRACE['on'])
            return original(a)
        with mock.patch.object(aws_pod, 'cmd_status', spy):
            self.launch(fake, argv=['status', 'i-0abc55555', '--region', 'eu-north-1', '--trace'])
            self.launch(self.fake(), argv=['status', 'i-0abc55555', '--region', 'eu-north-1'])
        self.assertEqual(seen, [True, False])


class DeleteTests(FlowBase):
    def fake(self, **k):
        return FakeAws(str(Path(self.tmp.name, 'pod')), **k)

    def test_a_terminate_that_does_not_take_is_not_verified_and_the_guard_stays(self):
        fake = self.fake(keep=True)
        code, printed = self.launch(fake, argv=argv('true', self.out))
        self.assertEqual(code, 3, printed)
        self.assertIn('DELETE NOT CONFIRMED', printed)
        self.assertIn('DELETE NOT VERIFIED', printed)
        self.assertFalse(fake.guard.terminated)
        self.assertEqual(job_record.ids('aws'), ['i-0000000000000001'])
        self.assertFalse(self.summary()['destroy_verified'])

    def test_a_volume_that_stays_is_deleted_and_the_delete_verified(self):
        fake = self.fake(keep_volumes=True)
        code, printed = self.launch(fake, argv=argv('true', self.out))
        self.assertEqual(code, 0, printed)
        self.assertEqual(len(fake.deleted_volumes), 1)
        self.assertEqual(fake.volumes, {})

    def test_a_volume_that_cannot_be_deleted_is_a_failed_delete_and_named(self):
        fake = self.fake(keep_volumes=True, undeletable_volumes=True)
        code, printed = self.launch(fake, argv=argv('true', self.out))
        self.assertEqual(code, 3, printed)
        self.assertIn('left behind: volume vol-', printed)

    def test_an_open_spot_request_is_cancelled_and_checked(self):
        fake = self.fake(spot_stays_open=True)
        code, printed = self.launch(fake, argv=argv('true', self.out))
        self.assertEqual(code, 0, printed)
        self.assertEqual(len(fake.cancelled), 1)

    def test_the_delete_is_checked_even_when_the_job_fails(self):
        fake = self.fake()
        code, printed = self.launch(fake, argv=argv('exit 3', self.out))
        self.assertEqual(code, 1, printed)
        self.assertEqual(fake.terminated[:1], ['i-0000000000000001'])
        self.assertTrue(self.summary()['destroy_verified'])

    def test_ctrl_c_in_the_wait_still_terminates(self):
        fake = self.fake()
        with mock.patch.object(aws_pod, 'first_record', mock.Mock(side_effect=KeyboardInterrupt)):
            code, printed = self.launch(fake, argv=argv('sleep 30', self.out))
        self.assertEqual(code, 1, printed)
        self.assertEqual(fake.terminated[:1], ['i-0000000000000001'])
        self.assertEqual((fake.volumes, fake.enis), ({}, {}))


class PreemptionTests(FlowBase):
    SYNC = ('--sync-every', '0.3', '--sync-max-mb', '1')

    def fake(self, **k):
        return FakeAws(str(Path(self.tmp.name, 'pod')), **k)

    def test_a_spot_interruption_keeps_the_synced_files_and_says_why(self):
        fake = self.fake(state_after=(40, 'shutting-down'), kill_on_stop=True,
                         reason=('Server.SpotInstanceTermination', 'Spot instance termination', 'instance-terminated-no-capacity'))
        code, printed = self.launch(fake, argv=argv('printf first > "$JOB_OUT/arm1.json"; sleep 60', self.out, *self.SYNC),
                                    patches=dict(SYNC_MIN_EVERY=0.05, SYNC_MIN_AGE=0.25))
        self.assertEqual(code, 1, printed)
        self.assertIn('PREEMPTED', printed)
        self.assertIn('Server.SpotInstanceTermination', printed)
        self.assertIn('instance-terminated-no-capacity', printed)
        self.assertIn('Files saved in', printed)
        self.assertEqual((self.out / 'arm1.json').read_text(), 'first')
        summary = self.summary()
        self.assertTrue(summary['preempted'])
        self.assertEqual(summary['via'], 'sync')
        self.assertTrue(summary['destroy_verified'])
        self.assertIn('preempted after', summary['spend_line'])

    def test_a_notice_on_the_console_makes_one_extra_sync_and_a_clear_message(self):
        fake = self.fake(notice_after=4)
        code, printed = self.launch(fake, argv=argv('printf early > "$JOB_OUT/e.txt"; sleep 3; printf late > "$JOB_OUT/l.txt"', self.out,
                                                    '--sync-every', '3000', '--sync-max-mb', '1'),
                                    patches=dict(SYNC_MIN_EVERY=0.05, SYNC_MIN_AGE=0.25))
        self.assertEqual(code, 0, printed)
        self.assertIn('SPOT INTERRUPTION NOTICE', printed)
        self.assertEqual(printed.count('SPOT INTERRUPTION NOTICE'), 1)
        self.assertEqual((self.out / 'l.txt').read_text(), 'late')


class GuardTests(unittest.TestCase):
    def test_waits_then_terminates_cancels_and_records_the_evidence(self):
        clock = [0.0]
        calls = []
        state = {'state': 'running', 'spot': 'active'}

        def call(service, region, action, params=None, **k):
            calls.append((clock[0], action))
            if action == 'TerminateInstances':
                state['state'] = 'terminated'
                return {}
            if action == 'DescribeInstances':
                return {'reservationSet': [{'instancesSet': [{'instanceId': 'i-0abc12345', 'instanceState': {'name': state['state']},
                                                              'tagSet': []}]}]}
            if action == 'DescribeSpotInstanceRequests':
                return {'spotInstanceRequestSet': [{'spotInstanceRequestId': 'sir-1', 'state': state['spot'], 'instanceId': 'i-0abc12345',
                                                    'status': {}}]}
            if action == 'CancelSpotInstanceRequests':
                state['spot'] = 'cancelled'
                return {}
            raise AssertionError(action)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(aws_pod, 'call', call), mock.patch.dict(os.environ, ENV):
            a = type('A', (), dict(instance_id='i-0abc12345', region='eu-north-1', label='lbl', deadline_epoch=str(time.time() + 600),
                                   evidence=os.path.join(tmp, 'g.json')))()
            code = aws_pod.cmd_guard(a, sleep=lambda s: clock.__setitem__(0, clock[0] + s), mono=lambda: clock[0])
            self.assertEqual(code, 0)
            terminate_at = [t for t, action in calls if action == 'TerminateInstances'][0]
            self.assertGreaterEqual(terminate_at, 599)
            self.assertIn('CancelSpotInstanceRequests', [c[1] for c in calls])
            self.assertEqual(json.loads(Path(tmp, 'g.json').read_text())['state'], 'destroyed')

    def test_far_deadline_and_bad_ids_are_refused_without_api(self):
        with mock.patch.object(aws_pod, 'call', mock.Mock(side_effect=AssertionError)), mock.patch.dict(os.environ, ENV):
            code = aws_pod.main(['guard', '--instance-id', 'i-0abc12345', '--region', 'eu-north-1', '--deadline-epoch',
                                 str(time.time() + 99999), '--evidence', '/nonexistent/g.json'])
            self.assertEqual(code, 2)
            code = aws_pod.main(['guard', '--instance-id', '123; rm -rf /', '--region', 'eu-north-1', '--deadline-epoch', '1',
                                 '--evidence', '/nonexistent/g.json'])
            self.assertEqual(code, 2)
            code = aws_pod.main(['guard', '--instance-id', 'i-0abc12345', '--region', 'eu-north-1.evil.com', '--deadline-epoch', '1',
                                 '--evidence', '/nonexistent/g.json'])
            self.assertEqual(code, 2)


class AttachAndToolTests(FlowBase):
    def fake(self, **k):
        return FakeAws(str(Path(self.tmp.name, 'pod')), **k)

    def start_instance(self, fake, command, minutes=10):
        """An instance the way `run` would have left it after its launcher died: running, with a job record."""
        secret = '5a' * 32
        bundle, digest = batch_pod.build_bundle(self.repo, [])
        deadline = time.time() + minutes * 60
        env = aws_pod.instance_env(bundle, digest, command, secret, deadline, minutes, 60, 8, 0, HF)
        label = 'msokc-aws-attach-test'
        text = aws_pod.render(aws_pod.files_for(env, 'img', deadline, minutes))
        params = aws_pod.run_params(label, 'p5en.48xlarge', AMI, '/dev/sda1', 150, 'subnet-0abc1234',
                                    base64.b64encode(aws_pod.user_data_bytes(text)).decode(), 11.9, True)
        instance_id = fake.ec2_RunInstances('eu-north-1', params)['instancesSet'][0]['instanceId']
        with mock.patch.dict(os.environ, {'MSOKC_JOBS_HOME': str(self.jobs)}):
            job_record.write(dict(provider='aws', id=instance_id, label=label, secret=secret, out=str(self.out), deadline_epoch=deadline,
                                  gpu='h200', count=8, created_epoch=time.time() - 30, rate_per_hour=6.8, once=0.0, uploads_sent=True,
                                  kind='spot', where='eu-north-1 eu-north-1b', purpose='attach test', region='eu-north-1', type='p5en.48xlarge',
                                  sync_every=0))
        return instance_id

    def test_records_take_ec2_ids_and_stay_apart_from_the_others(self):
        with mock.patch.dict(os.environ, {'MSOKC_JOBS_HOME': str(self.jobs)}):
            rec = dict(provider='aws', id='i-0abc12345', label='msokc-aws-x', secret='5a' * 32, out='/tmp/o',
                       deadline_epoch=time.time() + 600, gpu='h200', count=8, created_epoch=time.time())
            path = job_record.write(rec)
            self.assertEqual(path.name, 'aws-i-0abc12345.json')
            self.assertEqual(job_record.ids('aws'), ['i-0abc12345'])
            self.assertEqual(job_record.ids('nebius'), [])
            for bad in ('../x', 'i-', 'x', 'i-XYZ'):
                with self.assertRaises(job_record.NoRecord):
                    job_record.path('aws', bad)

    def test_attach_with_a_live_instance_downloads_and_terminates(self):
        fake = self.fake()
        instance_id = self.start_instance(fake, 'echo kept > "$JOB_OUT/k.txt"')
        code, printed = self.launch(fake, argv=['attach', instance_id])
        self.assertEqual(code, 0, printed)
        self.assertEqual((self.out / 'k.txt').read_text(), 'kept\n')
        self.assertEqual((fake.volumes, fake.enis), ({}, {}))
        self.assertEqual(job_record.ids('aws'), [])
        self.assertTrue((self.out / 'batch_vast' / 'summary.json').exists())

    def test_attach_all_runs_every_record(self):
        fake = self.fake()
        instance_id = self.start_instance(fake, 'true')
        ran = []
        with mock.patch.object(job_record, 'attach_all', lambda script, provider, say, spawn=None: ran.append(
                (Path(script).name, provider)) or {instance_id: 0}):
            code, printed = self.launch(fake, argv=['attach', '--all'])
        self.assertEqual((code, ran), (0, [('aws_pod.py', 'aws')]), printed)

    def test_attach_when_the_instance_is_gone_says_so(self):
        fake = self.fake()
        job_record.write(dict(provider='aws', id='i-0abc99999', label='msokc-aws-x', secret='5a' * 32, out=str(self.out),
                              deadline_epoch=time.time() + 600, gpu='h200', count=8, created_epoch=time.time() - 60, rate_per_hour=6.8,
                              region='eu-north-1'))
        code, printed = self.launch(fake, argv=['attach', 'i-0abc99999'])
        self.assertEqual(code, 1, printed)
        self.assertIn('already gone', printed)
        self.assertEqual(job_record.ids('aws'), [])

    def test_attach_without_a_record_is_refused(self):
        code, printed = self.launch(self.fake(), argv=['attach', 'i-0abc77777'])
        self.assertEqual(code, 2, printed)
        self.assertIn('results cannot be fetched', printed)

    def test_list_marks_instances_without_a_record_and_leftovers(self):
        fake = self.fake()
        instance_id = self.start_instance(fake, 'true')
        fake.volumes['vol-0ffffffffffffff1'] = dict(volumeId='vol-0ffffffffffffff1', status='available', tagSet=[{'key': 'msokc-label', 'value': 'x'}], of='i-gone')
        fake.ec2_DescribeVolumes = lambda r, p: {'volumeSet': list(fake.volumes.values())}
        code, printed = self.launch(fake, argv=['list', '--region', 'eu-north-1'])
        self.assertEqual(code, 0, printed)
        self.assertIn(instance_id, printed)
        self.assertIn('[has a record]', printed)
        self.assertIn('LEFTOVER VOLUME vol-0ffffffffffffff1', printed)
        fake.close()
        job_record.remove('aws', instance_id)
        code, printed = self.launch(self.fake(), argv=['list', '--region', 'eu-north-1'])
        self.assertEqual(code, 0, printed)

    def test_status_shows_the_state_and_the_console_age(self):
        fake = self.fake()
        instance_id = self.start_instance(fake, 'true')
        code, printed = self.launch(fake, argv=['status', instance_id, '--region', 'eu-north-1'])
        self.assertEqual(code, 0, printed)
        self.assertIn('"state": "running"', printed)
        self.assertIn('console_timestamp', printed)
        self.assertNotIn(SECRET_KEY, printed)
        code, printed = self.launch(self.fake(), argv=['status', 'i-0abc55555', '--region', 'eu-north-1'])
        self.assertEqual(code, 1, printed)

    def test_destroy_terminates_and_verifies_and_needs_a_region_without_a_record(self):
        fake = self.fake()
        instance_id = self.start_instance(fake, 'true')
        code, printed = self.launch(fake, argv=['destroy', instance_id])
        self.assertEqual(code, 0, printed)
        self.assertEqual(job_record.ids('aws'), [])
        self.assertIn('delete verified', printed)
        code, printed = self.launch(self.fake(), argv=['destroy', 'i-0abc44444'])
        self.assertEqual(code, 2, printed)
        self.assertIn('--region', printed)

    def test_debug_get_reads_only_and_masks(self):
        fake = self.fake()
        code, printed = self.launch(fake, argv=['debug-get', 'RunInstances', '--region', 'eu-north-1'])
        self.assertEqual(code, 2, printed)
        self.assertIn('only Describe*, Get* and List*', printed)
        code, printed = self.launch(fake, argv=['debug-get', 'GetPasswordData', '--region', 'eu-north-1'])
        self.assertEqual(code, 2, printed)
        fake.ec2_DescribeSubnets = lambda r, p: {'subnetSet': [{'subnetId': 'subnet-1', 'note': SECRET_KEY}]}
        code, printed = self.launch(fake, argv=['debug-get', 'DescribeSubnets', '--region', 'eu-north-1', '--param', 'Filter.1.Name=default-for-az'])
        self.assertEqual(code, 0, printed)
        self.assertIn('subnet-1', printed)
        self.assertNotIn(SECRET_KEY, printed)
        code, printed = self.launch(fake, argv=['debug-get', 'ListServiceQuotas', '--service', 'servicequotas', '--region', 'eu-north-1',
                                                '--json', '{"ServiceCode": "ec2"}'])
        self.assertEqual(code, 0, printed)
        self.assertIn('L-7212CCBC', printed)

    def test_quota_command_prints_names_codes_values_and_what_is_too_low(self):
        fake = self.fake(quota=96)
        code, printed = self.launch(fake, argv=['quota', '--region', 'eu-north-1'])
        self.assertEqual(code, 1, printed)
        self.assertIn('L-7212CCBC "All P Spot Instance Requests" 96 vCPU applied', printed)
        self.assertIn('TOO LOW', printed)
        self.assertIn('L-417A185B "Running On-Demand P instances" 0.0 vCPU applied', printed)
        self.assertIn('pending request: "All P Spot Instance Requests" to 192', printed)
        code, printed = self.launch(self.fake(quota=384), argv=['quota', '--region', 'eu-north-1'])
        self.assertIn('enough', printed)

    def test_price_with_a_key_prints_zones_scores_and_quota(self):
        fake = self.fake()
        code, printed = self.launch(fake, argv=['price', '--type', 'p5en.48xlarge'])
        self.assertEqual(code, 0, printed)
        self.assertIn('zone eu-north-1b', printed)
        self.assertIn('placement score 9', printed)
        self.assertIn('384 vCPU applied', printed)

    def test_reach_counts_an_auth_error_as_a_pass(self):
        class Opener:
            def open(self, request, timeout=None):
                raise http_error(400, '<Response><Errors><Error><Code>MissingParameter</Code></Error></Errors></Response>')
        out = io.StringIO()
        with mock.patch.object(aws_pod.bp, 'OPENER', Opener()), mock.patch.object(aws_pod, 'spot_feed', lambda: {('p5en.48xlarge', 'eu-north-1'): 6.7}), \
                contextlib.redirect_stdout(out):
            code = aws_pod.cmd_reach(None)
        self.assertEqual(code, 0, out.getvalue())
        self.assertIn('refuses the unsigned call: a pass', out.getvalue())
        self.assertIn('ec2 ca-central-1', out.getvalue())
        with mock.patch.object(aws_pod.bp, 'OPENER', mock.Mock(open=mock.Mock(side_effect=OSError('x')))), \
                mock.patch.object(aws_pod, 'spot_feed', lambda: {('p5en.48xlarge', 'eu-north-1'): 6.7}), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(aws_pod.cmd_reach(None), 1)

    def test_choices_and_bounds(self):
        for argv_ in (['run', '--type', 'p4d.24xlarge', '--cmd', 'x', '--out', 'o'], ['nonsense']):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                aws_pod.main(argv_)
        code, printed = self.launch(self.fake(), argv=argv('true', self.out, minutes='5'))
        self.assertEqual(code, 2, printed)
        code, printed = self.launch(self.fake(), argv=argv('true', self.out, '--zone', 'mars-1a'))
        self.assertEqual(code, 2, printed)
        code, printed = self.launch(self.fake(), argv=argv('true', self.out, region='eu-north-1.evil.com'))
        self.assertEqual(code, 2, printed)


class ProbeTests(FlowBase):
    def fake(self, **k):
        k.setdefault('gpus', A10G)
        k.setdefault('zone_prices', {'eu-north-1a': 0.55, 'eu-north-1b': 0.50, 'eu-north-1c': 0.60})
        return FakeAws(str(Path(self.tmp.name, 'pod')), **k)

    def probe(self, fake, *extra):
        with mock.patch.object(aws_pod, 'PROBE_CMD', 'printf "gpus: 1\\n" > "$JOB_OUT/probe.txt"; echo done'):
            return self.launch(fake, argv=['probe', '--minutes', '10', '--out', str(self.out), '--region', 'eu-north-1', *extra])

    def test_the_probe_runs_the_whole_path_on_a_cheap_gpu_and_terminates(self):
        fake = self.fake()
        code, printed = self.probe(fake)
        self.assertEqual(code, 0, printed)
        self.assertEqual((self.out / 'probe.txt').read_text(), 'gpus: 1\n')
        self.assertEqual(fake.created[0]['InstanceType'], 'g5.xlarge')
        self.assertEqual(fake.env['MSOKC_BIND'], '127.0.0.1')
        settings = parse_files(gzip.decompress(base64.b64decode(fake.created[0]['UserData'])).decode())['/opt/msokc/settings'][1].decode()
        self.assertIn('MODE=host', settings)
        self.assertIn('EXPECT_DISKS=1', settings)
        self.assertEqual(fake.terminated[:1], ['i-0000000000000001'])
        self.assertTrue(self.summary()['destroy_verified'])
        self.assertNotIn('HF_TOKEN', fake.env)  # the probe carries no Hugging Face token
        self.assert_clean(fake, printed)

    def test_the_probe_can_run_on_demand_when_the_spot_quota_for_g_is_zero(self):
        fake = self.fake()
        code, printed = self.probe(fake, '--on-demand')
        self.assertEqual(code, 0, printed)
        self.assertNotIn('InstanceMarketOptions.MarketType', fake.created[0])
        self.assertEqual(fake.created[0]['InstanceInitiatedShutdownBehavior'], 'terminate')

    def test_the_probe_refuses_a_price_above_its_own_cap(self):
        fake = self.fake(zone_prices={'eu-north-1a': 3.0, 'eu-north-1b': 3.0, 'eu-north-1c': 3.0})
        code, printed = self.probe(fake)
        self.assertEqual(code, 2, printed)
        self.assertEqual(fake.created, [])

    def test_the_probe_dry_run_prints_the_plan(self):
        fake = self.fake()
        with mock.patch.object(aws_pod, 'PROBE_CMD', 'true'):
            code, printed = self.launch(fake, argv=['probe', '--dry-run', '--region', 'eu-north-1'])
        self.assertEqual(code, 0, printed)
        self.assertEqual(self.non_get(fake), [])
        self.assertIn('g5.xlarge', printed)
        self.assertIn('Action=RunInstances', printed)
        self.assertIn('MODE=host', printed)


if __name__ == '__main__':
    unittest.main()
