"""Bounded diagnostics for our own worker; no host/container introspection."""
import faulthandler
import base64
import json
import math
import os
import re
import resource
import signal
import sys
import time
import traceback

ERROR_LINE = re.compile(r'Traceback|Error:|Exception:|File "|Fatal Python error|Segmentation fault|Aborted|core dumped|CUDA error|out of memory|^Killed\b', re.I)


def redact(value):
    if isinstance(value, dict):
        return {str(k): '[REDACTED]' if re.search(r'^(authorization|cookie|password|secret|api[_-]?key|access[_-]?token)$', str(k), re.I)
                else redact(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact(v) for v in value]
    if not isinstance(value, str):
        return value
    value = re.sub(r'https?://\S+', '[URL_REDACTED]', value)
    value = re.sub(r'(?i)(authorization\s*[:=]\s*(?:bearer\s+)?)[^\s,;]+', r'\1[REDACTED]', value)
    value = re.sub(r'(?i)((?:token|password|secret|api[_-]?key)\s*[=:]\s*)[^\s,;]+', r'\1[REDACTED]', value)
    return re.sub(r'\b(?:gh[pousr]_[A-Za-z0-9_]+|github_pat_[A-Za-z0-9_]+)\b', '[REDACTED]', value)


def safe_emit(emit, name, **fields):
    try:
        emit(name, **redact(fields))
    except Exception as exc:
        # Diagnostics must not turn a successful PPO/eval operation into failure.
        try:
            print(json.dumps({'event': 'diagnostic_emit_failed', 'error_type': type(exc).__name__}), flush=True)
        except Exception:
            pass


def capture_active_exception(emit, output_dir, *, scope):
    """Save the pending exception BEFORE cleanup can exit or replace it.

    Call from a finally block. No exception is consumed or re-raised here;
    the caller's original control flow remains in charge. Output is redacted
    and bounded; a file-write failure still leaves a structured log fallback.
    """
    kind, exc, tb = sys.exc_info()
    if kind is None:
        return False
    try:
        rendered = redact(''.join(traceback.format_exception(kind, exc, tb)))
        encoded = rendered.encode('utf-8', errors='replace')
        truncated = len(encoded) > 65536
        rendered = encoded[:65536].decode('utf-8', errors='ignore')
        # Encode AFTER redaction: LogMirror redacts every event again. Splitting
        # a redacted marker across text chunks would corrupt reconstruction.
        # Base64 also bounds JSON size for non-BMP exception messages.
        wire = base64.b64encode(rendered.encode('utf-8')).decode('ascii')
        chunks = [wire[i:i + 1000] for i in range(0, len(wire), 1000)]
        record = {'scope': scope, 'exception_type': kind.__name__,
                  'traceback': rendered, 'traceback_truncated': truncated,
                  'time': time.time()}
        file_written = False
        try:
            # OUT already exists; do not create directories or inspect the host.
            with (output_dir / 'exception_details.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(record) + '\n')
                stream.flush()
                os.fsync(stream.fileno())
            file_written = True
        except Exception as failure:
            safe_emit(emit, 'exception_receipt_write_failed', scope=scope,
                      error_type=type(failure).__name__)
        safe_emit(emit, 'pilot_exception', scope=scope, exception_type=kind.__name__,
                  traceback_chunks=len(chunks), traceback_truncated=truncated,
                  receipt_file_written=file_written)
        for index, chunk in enumerate(chunks):
            safe_emit(emit, 'pilot_exception_traceback', scope=scope,
                      chunk_index=index, encoding='base64-utf8', text=chunk)
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.flush()
            except Exception:
                pass
        return True
    except Exception as failure:
        safe_emit(emit, 'exception_capture_failed', scope=scope,
                  error_type=type(failure).__name__)
        return False


def enable_fault_diagnostics(emit):
    try:
        faulthandler.enable(file=sys.stderr, all_threads=True)
        safe_emit(emit, 'fault_diagnostics_enabled', all_threads=True)
        return True
    except (RuntimeError, OSError, ValueError) as exc:
        safe_emit(emit, 'fault_diagnostics_unavailable', error_type=type(exc).__name__)
        return False


def process_resources():
    # Linux getrusage describes this process only. No /proc, cgroups or metadata.
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return {'process_rss_peak_mib': round(usage.ru_maxrss / 1024.0, 2),
            'process_user_cpu_s': round(usage.ru_utime, 2),
            'process_system_cpu_s': round(usage.ru_stime, 2)}


def runtime_resources(torch_module=None):
    result = process_resources()
    if torch_module is not None:
        try:
            if torch_module.cuda.is_initialized():
                # Allocator counters only: no CUDA synchronization or kernels.
                result.update(cuda_allocated_mib=round(torch_module.cuda.memory_allocated() / 2**20, 2),
                    cuda_reserved_mib=round(torch_module.cuda.memory_reserved() / 2**20, 2),
                    cuda_peak_allocated_mib=round(torch_module.cuda.max_memory_allocated() / 2**20, 2))
        except Exception as exc:
            result['cuda_resource_error_type'] = type(exc).__name__
    return result


class RuntimeDiagnostics:
    def __init__(self, emit, torch_module=None, interval_seconds=10.0, clock=time.monotonic):
        self.emit = emit
        self.torch = torch_module
        self.clock = clock
        self.interval = interval_seconds
        self.last = -math.inf

    def mark(self, stage, **fields):
        try:
            resources = runtime_resources(self.torch)
        except Exception as exc:
            resources = {'resource_snapshot_error_type': type(exc).__name__}
        safe_emit(self.emit, 'runtime_diagnostic', stage=stage, resources=resources, **fields)

    def heartbeat(self, stage, **fields):
        now = self.clock()
        if now - self.last >= self.interval:
            self.last = now
            self.mark(stage, **fields)


class LogMirror:
    """Incremental child-log forwarding; preserve partial lines and bound reads."""
    def __init__(self, path, emit):
        self.path = path
        self.emit = emit
        self.offset = 0
        self.pending = ''
        self.ready = False
        self.truncated_lines = 0
        self.seen_error_lines = 0
        self.training_block_lines = None

    def _line(self, line):
        position = line.find('{"event":')
        if position >= 0:
            try:
                record, _ = json.JSONDecoder().raw_decode(line[position:])
                name = record.pop('event')
                if name == 'checkpoint_loaded':
                    self.ready = True
                if len(json.dumps(record)) < 4500:
                    safe_emit(self.emit, name, **record)
                else:
                    safe_emit(self.emit, 'child_event_too_large', event_name=str(name)[:100])
            except (ValueError, TypeError):
                pass
        # Forward only the native runner's bounded training-summary block,
        # never arbitrary simulator/SDK stdout. Sanitization remains mandatory.
        plain = re.sub(r'\x1b\[[0-9;]*m', '', line).strip()
        if re.fullmatch(r'#{20,}', plain):
            self.training_block_lines = 0
        if self.training_block_lines is not None and position < 0:
            if plain and self.training_block_lines < 120:
                safe_emit(self.emit, 'training_console_line', line=redact(plain)[:700])
                self.training_block_lines += 1
            if plain.startswith('ETA:') or self.training_block_lines >= 120:
                self.training_block_lines = None
        if ERROR_LINE.search(line):
            self.seen_error_lines += 1
            if self.seen_error_lines <= 40:
                safe_emit(self.emit, 'child_error_line', line=redact(line)[:700], occurrence=self.seen_error_lines)

    def poll(self, final=False):
        with self.path.open('rb') as stream:
            stream.seek(self.offset)
            raw = stream.read(262144)
            self.offset = stream.tell()
        text = self.pending + raw.decode('utf-8', errors='replace')
        lines = text.split('\n')
        self.pending = lines.pop()
        for line in lines:
            self._line(line)
        if len(self.pending) > 16384:
            self._line(self.pending[:16384])
            self.pending = ''
            self.truncated_lines += 1
        if final and self.pending and len(raw) < 262144:
            self._line(self.pending)
            self.pending = ''
        return self.ready


class WorkerInterrupted(BaseException):
    def __init__(self, signum):
        self.signum = signum
        super().__init__('Worker received signal ' + str(signum))


def install_worker_signal_handlers(emit):
    previous = {}
    def handler(signum, frame):
        safe_emit(emit, 'worker_signal_received', signum=signum)
        raise WorkerInterrupted(signum)
    for signum in [signal.SIGTERM, signal.SIGINT]:
        previous[signum] = signal.signal(signum, handler)
    return previous


def restore_worker_signal_handlers(previous):
    for signum, handler in previous.items():
        signal.signal(signum, handler)


def child_exit_details(returncode):
    return {'exit_code': returncode, 'terminated_by_signal': -returncode if returncode < 0 else None}