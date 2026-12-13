"""One explicit candidate axis, with strict Python and native flag readback.

This prepares a hypothesis test; it does not establish that fast shutdown caused
the previous failure. Normal close-return and all result gates remain required.
"""


def request_graceful_shutdown(arguments):
    # AppLauncher consumes an argparse Namespace. If this setting is ignored,
    # verify_graceful_shutdown aborts before policy rollout, never assumes success.
    arguments.fast_shutdown = False


def verify_graceful_shutdown(app, native_fast_shutdown):
    attributes = vars(app) if hasattr(app, '__dict__') else {}
    config = attributes.get('config')
    if not isinstance(config, dict) or config.get('fast_shutdown') is not False:
        raise RuntimeError('Requested fast_shutdown=False not observed in SimulationApp.config')
    if native_fast_shutdown is not False:
        raise RuntimeError('Requested native /app/fastShutdown=False not observed')
    return {
        'requested_fast_shutdown': False,
        'observed_python_fast_shutdown': False,
        'observed_native_fast_shutdown': False,
        'configuration_readback_verified': True,
        'native_close_return_verified': False,
        'root_cause_confirmed': False,
    }