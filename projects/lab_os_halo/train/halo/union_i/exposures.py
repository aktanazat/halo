"""Row identity helpers from the historical trainer kit.

All instruments, data and replays are simulated. No real hardware was used.
"""
import json

ROW_ID = 'trainloop_row_id'

def wire(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode('ascii')


def inline_image_parts(prompt):
    turns = json.loads(prompt) if isinstance(prompt, str) else prompt
    return (part for turn in turns if isinstance(turn.get('content'), list)
            for part in turn['content'] if part.get('type') == 'image')


def has_images(images, prompt):
    return bool(images) or next(inline_image_parts(prompt), None) is not None
