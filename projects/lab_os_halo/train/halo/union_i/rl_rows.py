"""Historical Union-I plan validation and row staging.

All instruments, data and replays are simulated. No real hardware was used.
"""
from collections import Counter
from hashlib import sha256
import json
import re

DISCLOSURE = 'All instruments, data and replays are simulated. No real hardware was used.'
ROW_ID = 'trainloop_row_id'
SHA = re.compile(r'[0-9a-f]{64}')
SUITE = re.compile(r'[a-z][a-z0-9_]{1,31}')
MIX_KEYS = frozenset({'rows', 'steps', 'gradient_accumulation', 'repeat_factor', 'extra_repeats', 'suite_counts'})
PLAN_KEYS = frozenset({'source_row_ids', 'row_sha256_including_lf', 'updates', 'classes'})
# Row classes the RLPush job can train. replay_vision needs the replay image archive and a pixel-rendering proof;
# neither is carried by this job, so check_plan refuses it by name.
ROW_CLASSES = ('self_text', 'teacher', 'replay_text')
OWN_ROW_KEYS = frozenset({'prompt', 'tools', ROW_ID})
REPLAY_ROW_KEYS = frozenset({'images', 'prompt', 'source', 'tools', ROW_ID})

def need(condition, message):
    if not condition:
        raise ValueError(message)


def wire(obj):
    return json.dumps(obj, ensure_ascii=True, allow_nan=False, sort_keys=True, separators=(',', ':')).encode('ascii') + b'\n'


def unique_object(pairs):
    fields = dict(pairs)
    need(len(fields) == len(pairs), 'duplicate JSON key')
    return fields


def parse_unique(data):
    """Parse JSON, rejecting duplicate keys and non-finite numbers."""
    def refuse(_):
        raise ValueError('non-finite JSON number')
    return json.loads(data, object_pairs_hook=unique_object, parse_constant=refuse)


def schedule_sha(plan):
    return sha256(wire({key: plan[key] for key in ('source_row_ids', 'row_sha256_including_lf', 'updates')})).hexdigest()


def check_mix(mix, namespace_rows, namespace_steps):
    need(isinstance(mix, dict) and set(mix) == MIX_KEYS, 'mix controls differ')
    rows, steps, width, repeat = (mix[k] for k in ('rows', 'steps', 'gradient_accumulation', 'repeat_factor'))
    need(all(type(v) is int for v in (rows, steps, width, repeat)) and 1 <= rows <= namespace_rows and
         1 <= steps <= namespace_steps and 1 <= width <= 32 and 1 <= repeat <= 16, 'mix geometry differs')
    extra = mix['extra_repeats']
    need(isinstance(extra, dict) and all(re.fullmatch(r'0|[1-9][0-9]*', k) and int(k) < rows and
         type(v) is int and 1 <= v <= 16 for k, v in extra.items()), 'declared repeats differ')
    need(rows * repeat + sum(extra.values()) == steps * width, 'declared exposures do not fill steps x accumulation')
    suites = mix['suite_counts']
    need(isinstance(suites, dict) and suites and all(SUITE.fullmatch(k) and type(v) is int and v >= 0
         for k, v in suites.items()) and sum(suites.values()) == rows, 'suite counts do not sum to the row count')
    return mix


def check_plan(plan, mix):
    """Check the exposure plan against the sealed mix controls (row ids, windows, repeats, classes)."""
    need(isinstance(plan, dict) and set(plan) == PLAN_KEYS, 'plan fields differ')
    ids, digests, windows, classes = (plan[k] for k in ('source_row_ids', 'row_sha256_including_lf', 'updates', 'classes'))
    rows, steps, width = mix['rows'], mix['steps'], mix['gradient_accumulation']
    need(not isinstance(classes, list) or 'replay_vision' not in classes,
         'replay_vision rows need the replay image archive and a pixel-rendering proof; this job carries neither')
    need(isinstance(ids, list) and len(ids) == rows and all(type(i) is int and i >= 0 for i in ids) and
         len(set(ids)) == rows and isinstance(digests, list) and len(digests) == rows and
         all(isinstance(h, str) and SHA.fullmatch(h) for h in digests) and
         isinstance(classes, list) and len(classes) == rows and all(c in ROW_CLASSES for c in classes),
         'plan row identity or modality differs')
    need(isinstance(windows, list) and len(windows) == steps and
         all(isinstance(w, list) and len(w) == width and all(type(i) is int and 0 <= i < rows for i in w)
             for w in windows), 'plan windows differ from the sealed steps and accumulation')
    seen = Counter(i for window in windows for i in window)
    need(all(seen[i] == mix['repeat_factor'] + mix['extra_repeats'].get(str(i), 0) for i in range(rows)) and
         sum(seen.values()) == steps * width, 'plan exposure counts differ from the declared repeats')


def check_rows(path, plan):
    count = 0
    with path.open('rb') as stream:
        for index, line in enumerate(stream):
            need(index < len(plan['source_row_ids']) and line.endswith(b'\n') and
                 sha256(line).hexdigest() == plan['row_sha256_including_lf'][index], 'mix row bytes or order differ')
            row = json.loads(line)
            kind = plan['classes'][index]
            need(isinstance(row, dict) and set(row) == (OWN_ROW_KEYS if kind == 'self_text' else REPLAY_ROW_KEYS) and
                 type(row[ROW_ID]) is int and row[ROW_ID] == plan['source_row_ids'][index],
                 'row identity or image source differs')
            if kind == 'self_text':
                need(isinstance(row['tools'], list), 'row tools differ from legacy input')
            else:
                # Replay rows are the full507 rows verbatim: JSON-encoded prompt and tools strings, images null, a source label.
                need(row['images'] is None and isinstance(row['source'], str) and bool(row['source']) and
                     isinstance(row['prompt'], str) and isinstance(row['tools'], str) and
                     isinstance(json.loads(row['tools']), list), 'replay row differs from the full507 row schema')
            turns = row.get('prompt')
            if isinstance(turns, str):
                turns = json.loads(turns)
            need(isinstance(turns, list) and turns and all(isinstance(turn, dict) for turn in turns),
                 'row prompt differs from legacy input')
            for turn in turns:
                content = turn.get('content')
                if not isinstance(content, list):
                    need(content is None or isinstance(content, str), 'unsupported turn content')
                    continue
                for part in content:
                    need(isinstance(part, dict) and set(part) == {'type', 'text'} and
                         part['type'] == 'text' and isinstance(part['text'], str), 'content parts must be text-only')
            # a text class never carries image parts: the part check above refuses them
            count += 1
    need(count == len(plan['source_row_ids']), 'mix row count differs')


def staged_line(line, kind):
    """Own rows gain an empty images list; replay rows already carry "images": null and stay byte-identical."""
    if kind != 'self_text':
        return line
    end = len(line.rstrip(b' \t\r\n'))
    need(end > 0 and line[end - 1:end] == b'}', 'row must end in an object')
    return line[:end - 1] + b',"images":[]}' + line[end:]


def stage_mix(raw_path, staged_path, plan):
    check_rows(raw_path, plan)
    digest, size = sha256(), 0
    with raw_path.open('rb') as source, staged_path.open('wb') as target:
        for line, kind in zip(source, plan['classes']):
            staged = staged_line(line, kind)
            target.write(staged)
            digest.update(staged)
            size += len(staged)
    return {'sha256': digest.hexdigest(), 'bytes': size}


def check_staged_mix(raw_path, staged_path, plan):
    check_rows(raw_path, plan)
    with raw_path.open('rb') as source, staged_path.open('rb') as staged:
        for line, kind in zip(source, plan['classes']):
            need(staged.readline() == staged_line(line, kind), 'staged row differs from raw derivation')
        need(not staged.read(1), 'staged mix has extra rows')
