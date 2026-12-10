"""CPU-only positive and negative tests; no network or platform tasks."""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
import uuid

import torch

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('verify_probe', ROOT / 'flux/verify_collection_probe.py')
verifier = importlib.util.module_from_spec(spec)
spec.loader.exec_module(verifier)
torch.set_num_threads(1)


class VerifyProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.work = Path(os.environ.get('PROBE_TEST_ROOT', str(ROOT / 'logs/verifier_cpu_tests'))) / uuid.uuid4().hex
        cls.work.mkdir(parents=True, exist_ok=False)
        cls.label = 'PROBE_OFFLINE_' + uuid.uuid4().hex
        run = subprocess.run([sys.executable, str(ROOT / 'flux/collection_probe.py'),
                              '--label', cls.label, '--output-root', str(cls.work),
                              '--wait-seconds', '0'], capture_output=True, text=True, timeout=30)
        if run.returncode:
            raise AssertionError(run.stderr)
        cls.checkpoint = cls.work / cls.label / 'model_0.pt'
        cls.receipt = cls.work / cls.label / 'local-receipt.json'
        cls.original = json.loads(cls.receipt.read_text())

    def receipt_variant(self, **changes):
        receipt = copy.deepcopy(self.original)
        receipt.update(changes)
        path = self.work / (uuid.uuid4().hex + '.json')
        path.write_text(json.dumps(receipt))
        return path

    def payload_variant(self, mutate):
        payload = torch.load(self.checkpoint, map_location='cpu', weights_only=True)
        mutate(payload)
        path = self.work / (uuid.uuid4().hex + '.pt')
        torch.save(payload, path)
        receipt = self.receipt_variant(bytes=path.stat().st_size,
                                       sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        return path, receipt

    def test_valid_file_does_not_claim_platform_origin(self):
        result = verifier.verify(self.checkpoint, self.receipt, self.label)
        self.assertEqual(result['status'], 'file_integrity_verified')
        self.assertFalse(result['platform_origin_verified'])
        self.assertTrue(result['requires_external_task_registration_check'])

    def test_wrong_sha_rejected(self):
        with self.assertRaisesRegex(ValueError, 'SHA256 mismatch'):
            verifier.verify(self.checkpoint, self.receipt_variant(sha256='0' * 64), self.label)

    def test_wrong_size_rejected(self):
        with self.assertRaisesRegex(ValueError, 'byte count mismatch'):
            verifier.verify(self.checkpoint, self.receipt_variant(bytes=self.original['bytes'] + 1), self.label)

    def test_wrong_label_rejected(self):
        with self.assertRaisesRegex(ValueError, 'label mismatch'):
            verifier.verify(self.checkpoint, self.receipt, 'PROBE_DIFFERENT')

    def test_training_identity_rejected(self):
        with self.assertRaisesRegex(ValueError, 'PROBE_ label'):
            verifier.verify(self.checkpoint, self.receipt, 'TASK_20261210_062')

    def test_non_probe_receipt_rejected(self):
        with self.assertRaisesRegex(ValueError, 'synthetic-probe marker'):
            verifier.verify(self.checkpoint, self.receipt_variant(probe_only=False), self.label)

    def test_non_probe_checkpoint_rejected_even_with_matching_hash(self):
        path, receipt = self.payload_variant(lambda p: p.update(not_a_robot_policy=False))
        with self.assertRaisesRegex(ValueError, 'not-a-policy markers'):
            verifier.verify(path, receipt, self.label)

    def test_nonzero_tensor_rejected_even_with_matching_hash(self):
        def mutate(payload):
            payload['model_state_dict']['synthetic_probe_tensor'][0] = 1.0
        path, receipt = self.payload_variant(mutate)
        with self.assertRaisesRegex(ValueError, 'finite zeros'):
            verifier.verify(path, receipt, self.label)

    def test_wrong_shape_rejected_even_with_matching_hash(self):
        def mutate(payload):
            tensor = payload['model_state_dict']['synthetic_probe_tensor']
            payload['model_state_dict']['synthetic_probe_tensor'] = tensor.reshape(2045, 1000)
        path, receipt = self.payload_variant(mutate)
        with self.assertRaisesRegex(ValueError, 'shape mismatch'):
            verifier.verify(path, receipt, self.label)

    def test_cli_failure_returns_nonzero(self):
        run = subprocess.run([sys.executable, str(ROOT / 'flux/verify_collection_probe.py'),
                              '--checkpoint', str(self.checkpoint), '--receipt', str(self.receipt),
                              '--expected-label', 'PROBE_DIFFERENT'], capture_output=True, text=True, timeout=20)
        self.assertEqual(run.returncode, 1)
        self.assertEqual(json.loads(run.stdout)['status'], 'verification_failed')


if __name__ == '__main__':
    unittest.main(verbosity=2)