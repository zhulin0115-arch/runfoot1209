"""Read-only diagnostics for the user's simulator, never a shutdown workaround.

Only the invoked close method and allowlisted fast_shutdown flags are recorded.
Source is stored as data, never executed. No environment, networking, or retries.
"""
import hashlib
import inspect
from collections.abc import Mapping

MAX_SOURCE_BYTES = 65536


def capture_shutdown(app):
    record = {
        'schema_version': 1,
        'app_type': type(app).__module__ + '.' + type(app).__qualname__,
        'configuration_changed': False,
        'source_available': False,
        'effective_fast_shutdown_known': False,
        'instance_flags': [],
        'default_flags': [],
    }
    # Do not enumerate arbitrary properties or dump application configuration.
    attributes = vars(app) if hasattr(app, '__dict__') else {}
    candidates = [('instance.fast_shutdown', attributes.get('fast_shutdown'))]
    for name in ('config', '_config', '_simulation_app_config', '_sim_app_config'):
        config = attributes.get(name)
        if isinstance(config, Mapping) and 'fast_shutdown' in config:
            candidates.append(('instance.' + name + '.fast_shutdown', config['fast_shutdown']))
    for origin, value in candidates:
        if type(value) is bool:
            record['instance_flags'].append({'origin': origin, 'value': value})
    values = {flag['value'] for flag in record['instance_flags']}
    # An observed Python config value is not proof the native application used it.
    record['instance_flags_consistent'] = len(values) <= 1
    for name in ('DEFAULT_LAUNCHER_CONFIG', '_DEFAULT_LAUNCHER_CONFIG'):
        config = getattr(type(app), name, None)
        if isinstance(config, Mapping) and type(config.get('fast_shutdown')) is bool:
            record['default_flags'].append({'origin': 'class.' + name + '.fast_shutdown',
                                            'value': config['fast_shutdown']})
    try:
        close = app.close
        record['close_qualname'] = getattr(close, '__qualname__', type(close).__qualname__)
        record['close_module'] = getattr(close, '__module__', None)
        record['close_signature'] = str(inspect.signature(close))
        source = inspect.getsource(close)
        payload = source.encode('utf-8')
        record['close_source_sha256'] = hashlib.sha256(payload).hexdigest()
        record['close_source_bytes'] = len(payload)
        if len(payload) <= MAX_SOURCE_BYTES:
            record['close_source'] = source
            record['source_available'] = True
        else:
            record['source_error'] = 'source_exceeds_capture_limit'
    except (OSError, TypeError, ValueError, AttributeError) as exc:
        record['source_error'] = type(exc).__name__
    return record