"""Synthetic checkpoint collection probe: no robot, training, input data or network.

For a NEW, explicitly labelled probe task only; never run under an old task ID.
Local execution verifies the file only. Only a separate platform download can
verify SDK collection. A probe task may still consume billable platform compute.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import time


def emit(event, **fields):
    print(json.dumps({'event': event, 'probe_only': True, **fields}), flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--label',required=True)
    parser.add_argument('--output-root',type=Path,
                        default=Path(__file__).resolve().parents[1]/'logs'/'collection_probe')
    parser.add_argument('--wait-seconds',type=int,default=120)
    args=parser.parse_args()
    if not re.fullmatch(r'PROBE_[A-Za-z0-9_-]{1,70}',args.label):
        parser.error('Use a distinct PROBE_ label, never a real training task ID')
    if not 0 <= args.wait_seconds <= 180:
        parser.error('wait-seconds must be between 0 and 180')
    out=args.output_root.resolve()/args.label
    out.mkdir(parents=True,exist_ok=False)
    emit('collection_probe_started',label=args.label,training=False,device='cpu')
    import torch
    torch.set_num_threads(1)
    pending=out/'checkpoint.pending'
    target=out/'model_0.pt'
    payload={'probe_only': True, 'not_a_robot_policy': True, 'iter': 0,
             'model_state_dict': {'synthetic_probe_tensor': torch.zeros(2045000,device='cpu')},
             'optimizer_state_dict': {}, 'infos': {'purpose': 'SDK collection probe only'}}
    with pending.open('xb') as stream:
        torch.save(payload,stream)
        stream.flush()
        os.fsync(stream.fileno())
    # A fresh, exclusively created output directory prevents replacement of an
    # existing checkpoint. The .pending extension avoids a partially written PT.
    pending.rename(target)
    actual=torch.load(target,map_location='cpu',weights_only=True)
    assert actual['probe_only'] is True and actual['not_a_robot_policy'] is True
    assert actual['model_state_dict']['synthetic_probe_tensor'].shape==(2045000,)
    digest=hashlib.sha256(target.read_bytes()).hexdigest()
    receipt={'label':args.label,'file_name':target.name,'bytes':target.stat().st_size,
             'sha256':digest,'probe_only':True,'local_load_verified':True,
             'platform_download_verified':False}
    with (out/'local-receipt.json').open('x') as stream:
        json.dump(receipt,stream,indent=2)
    emit('collection_probe_local_saved',**{k:v for k,v in receipt.items() if k!='probe_only'})
    # A bounded observation window, NOT a documented SDK flush guarantee.
    deadline=time.monotonic()+args.wait_seconds
    while time.monotonic()<deadline:
        time.sleep(min(10,max(0,deadline-time.monotonic())))
        emit('collection_probe_observation_window',seconds_left=round(max(0,deadline-time.monotonic())))
    emit('collection_probe_process_finished',platform_download_verified=False,
         note='Verify model listing and independent post-exit download externally')
    return 0


if __name__=='__main__':
    raise SystemExit(main())