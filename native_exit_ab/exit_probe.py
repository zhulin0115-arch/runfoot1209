"""Diagnostic-only Python exit markers; never suppress signals or force exit."""
import atexit
import faulthandler
import json
import time
from pathlib import Path


class ExitProbe:
    def __init__(self, out, case):
        self.out = Path(out)
        self.case = case
        self.out.mkdir(parents=True, exist_ok=True)
        # Kept open until process exit, including interpreter finalization.
        self.fault_stream = (self.out / 'python-fault.log').open('xb', buffering=0)
        self.rearm('before_native_import')
        atexit.register(self.mark, 'python_atexit_reached')

    def mark(self, phase, **fields):
        row = {'event': 'exit_probe', 'case': self.case, 'phase': phase,
               'time_unix': time.time(), **fields}
        with (self.out / 'exit-probe.jsonl').open('a') as stream:
            stream.write(json.dumps(row, allow_nan=False) + '\n')
            stream.flush()
        print(json.dumps(row, allow_nan=False), flush=True)

    def rearm(self, where):
        faulthandler.enable(file=self.fault_stream, all_threads=True)
        self.mark('faulthandler_armed', where=where,
                  python_reports_enabled=faulthandler.is_enabled())


def instrumented_session(base_class, probe):
    class InstrumentedSession(base_class):
        def close_app(self, where):
            probe.rearm('immediately_before_app_close')
            probe.mark('session_close_enter', where=where)
            result = super().close_app(where)
            probe.mark('session_close_returned', where=where)
            return result

        def run(self, function):
            result = super().run(function)
            probe.mark('session_run_returned', returncode=result)
            return result
    return InstrumentedSession