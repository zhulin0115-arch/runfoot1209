"""Read-only verification of a downloaded synthetic probe against its receipt.

File integrity does not establish platform origin or task registration. Check
those separately using the platform task record after the producer has exited.
Never use this tool to evaluate or deploy a robot policy.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify(checkpoint, receipt_path, expected_label):
    require(re.fullmatch(r'PROBE_[A-Za-z0-9_-]{1,70}', expected_label) is not None,
            'Expected label must be a distinct PROBE_ label')
    receipt_path = Path(receipt_path)
    require(receipt_path.stat().st_size <= 16384, 'Receipt is unexpectedly large')
    receipt = json.loads(receipt_path.read_text())
    require(isinstance(receipt, dict), 'Receipt must be a JSON object')
    require(receipt.get('label') == expected_label, 'Receipt label mismatch')
    require(receipt.get('file_name') == 'model_0.pt', 'Unexpected receipt filename')
    require(receipt.get('probe_only') is True, 'Receipt lacks synthetic-probe marker')
    require(receipt.get('local_load_verified') is True, 'Receipt lacks local load verification')
    size = receipt.get('bytes')
    require(type(size) is int and 8180000 <= size <= 9000000,
            'Receipt size outside synthetic-probe bounds')
    digest = receipt.get('sha256')
    require(isinstance(digest, str) and re.fullmatch(r'[0-9a-f]{64}', digest) is not None,
            'Receipt SHA256 is malformed')
    checkpoint = Path(checkpoint)
    require(checkpoint.stat().st_size == size, 'Downloaded byte count mismatch')
    data = checkpoint.read_bytes()
    require(hashlib.sha256(data).hexdigest() == digest, 'Downloaded SHA256 mismatch')
    import torch
    # Load the same bytes that were hashed, not a second read of a mutable path.
    payload = torch.load(io.BytesIO(data), map_location='cpu', weights_only=True)
    require(isinstance(payload, dict), 'Checkpoint must contain a dictionary')
    require(payload.get('probe_only') is True and payload.get('not_a_robot_policy') is True,
            'Checkpoint lacks synthetic/not-a-policy markers')
    require(type(payload.get('iter')) is int and payload['iter'] == 0, 'Unexpected probe iteration')
    state = payload.get('model_state_dict')
    require(isinstance(state, dict) and set(state) == {'synthetic_probe_tensor'},
            'Unexpected model state: not the synthetic probe')
    tensor = state['synthetic_probe_tensor']
    require(isinstance(tensor, torch.Tensor) and tuple(tensor.shape) == (2045000,),
            'Synthetic tensor shape mismatch')
    require(tensor.device.type == 'cpu' and tensor.dtype == torch.float32,
            'Synthetic tensor dtype/device mismatch')
    require(bool(torch.isfinite(tensor).all()) and int(torch.count_nonzero(tensor)) == 0,
            'Synthetic tensor must contain only finite zeros')
    require(payload.get('optimizer_state_dict') == {}, 'Unexpected optimizer state')
    return {'status': 'file_integrity_verified', 'label': expected_label,
            'bytes': size, 'sha256': digest, 'probe_only': True,
            'not_a_robot_policy': True, 'platform_origin_verified': False,
            'requires_external_task_registration_check': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--receipt', required=True, type=Path)
    parser.add_argument('--expected-label', required=True)
    args = parser.parse_args()
    try:
        result = verify(args.checkpoint, args.receipt, args.expected_label)
    except Exception as exc:
        print(json.dumps({'status': 'verification_failed', 'error': str(exc),
                          'platform_origin_verified': False}), flush=True)
        return 1
    print(json.dumps(result), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())