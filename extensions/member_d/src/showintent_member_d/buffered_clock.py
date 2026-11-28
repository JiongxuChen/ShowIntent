"""D's source-time availability in a delayed-playback buffer."""

from .events import require_ms


def buffered_available_at(end_ms, completion_ms, buffer_ms):
    for name,value in [('end_ms',end_ms),('completion_ms',completion_ms),('buffer_ms',buffer_ms)]:require_ms(value,name)
    if completion_ms<end_ms:raise ValueError('ASR completion cannot precede spoken end')
    return max(end_ms,completion_ms-buffer_ms)
