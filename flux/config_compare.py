"""Strict config comparison across native slice and captured JSON encodings."""


def canonical(value):
    if isinstance(value, slice):
        return {'slice_start': value.start, 'slice_stop': value.stop, 'slice_step': value.step}
    if callable(value):
        return value.__module__ + '.' + value.__name__
    if isinstance(value, dict):
        return {key: canonical(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [canonical(item) for item in value]
    if isinstance(value, str):
        return value.replace(':', '.')
    return value


def count_native_slices(value):
    if isinstance(value, slice):
        return 1
    if isinstance(value, dict):
        return sum(count_native_slices(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return sum(count_native_slices(item) for item in value)
    return 0


def diagnostic_value(value):
    """Bound each logged value; unsupported objects emit only their type."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return value[:400]
    return {'type': type(value).__name__}


def differences(left, right, path=''):
    left, right = canonical(left), canonical(right)
    result = []
    if isinstance(left, dict) and isinstance(right, dict):
        for key in sorted(left.keys() | right.keys()):
            subpath = path + '.' + str(key) if path else str(key)
            if key not in left or key not in right:
                result.append({'path': subpath, 'kind': 'missing_key',
                               'actual_present': key in left, 'expected_present': key in right})
            else:
                result.extend(differences(left[key], right[key], subpath))
    elif isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            result.append({'path': path, 'kind': 'length_mismatch',
                           'actual_length': len(left), 'expected_length': len(right)})
        for index, (a, b) in enumerate(zip(left, right)):
            result.extend(differences(a, b, f'{path}[{index}]'))
    elif left != right:
        result.append({'path': path, 'kind': 'value_mismatch',
                       'actual': diagnostic_value(left), 'expected': diagnostic_value(right)})
    return result