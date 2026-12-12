"""Stage and verify the released Union-I rows and placement order.

All instruments, data and replays are simulated. No real hardware was used.
"""
from collections import Counter
import hashlib
import json
import struct

import rl_rows as rows

PARQUET_SHA256 = '76ce1048456a077274081256fc2b3fbca620e9250f3967476a21189d0422e255'


def stage_release(recipe, public_plan, parquet, inputs):
    """Translate the public positions to the unchanged trainer's local contract."""
    import pyarrow.parquet as pq

    arm, geometry = recipe['expected'], recipe['mix']
    steps, width, count = geometry['steps'], geometry['gradient_accumulation'], geometry['rows']
    placements = public_plan['placements']
    rows.need(set(public_plan) == {'disclosure', 'dataset', 'placements'} and
              public_plan['disclosure'] == recipe['disclosure'] and isinstance(placements, list) and
              len(placements) == steps * width, 'invalid public plan geometry')
    updates = [[] for _ in range(steps)]
    for position, placement in enumerate(placements):
        u, slot = divmod(position, width)
        rows.need(set(placement) == {'update', 'slot', 'row_index', 'token_sha256'} and
                  type(placement['update']) is int and placement['update'] == u + 1 and
                  type(placement['slot']) is int and placement['slot'] == slot + 1 and
                  type(placement['row_index']) is int and 0 <= placement['row_index'] < count and
                  isinstance(placement['token_sha256'], str) and rows.SHA.fullmatch(placement['token_sha256']),
                  'invalid placement in public plan')
        updates[u].append(placement['row_index'])

    # Read only the release bytes and their ordinal, not the auxiliary audit columns.
    plan = dict(source_row_ids=[], row_sha256_including_lf=[], classes=[], updates=updates)
    raw_path = inputs / 'mix.raw.jsonl'
    sha, size = hashlib.sha256(), 0
    with parquet.open('rb') as source:
        rows.need(hashlib.file_digest(source, 'sha256').hexdigest() == PARQUET_SHA256,
                  'dataset Parquet does not match the pinned Hub file')
        source.seek(0)
        with raw_path.open('xb') as raw, pq.ParquetFile(source) as table:
            rows.need(table.metadata.num_rows == count, 'released row count differs')
            for batch in table.iter_batches(batch_size=64, columns=['row_index', 'released_row']):
                for index, line in zip(batch.column(0).to_pylist(), batch.column(1).to_pylist(), strict=True):
                    rows.need(type(index) is int and index == len(plan['source_row_ids']) and
                              isinstance(line, bytes) and line.endswith(b'\n'), 'released row order differs')
                    row = rows.parse_unique(line)
                    plan['source_row_ids'].append(row[rows.ROW_ID])
                    plan['row_sha256_including_lf'].append(hashlib.sha256(line).hexdigest())
                    # Both replay classes were text. The trainer uses classes only for the pixel check.
                    plan['classes'].append('replay_text' if 'images' in row else 'self_text')
                    sha.update(line)
                    size += len(line)
                    raw.write(line)
    mix_pin = {'sha256': sha.hexdigest(), 'bytes': size}
    rows.need(mix_pin['sha256'] == recipe['released_mix']['sha256'], 'released row bytes differ')
    counts = Counter(i for window in updates for i in window)
    repeat = geometry['repeat_factor']
    mix = geometry | {'extra_repeats': {str(i): n - repeat for i, n in counts.items() if n > repeat}}
    rows.check_mix(mix, 4000, 200)
    rows.check_plan(plan, mix)
    staged_pin = rows.stage_mix(raw_path, inputs / 'mix.jsonl', plan)
    plan_bytes = rows.wire(plan)
    plan_pin = {'sha256': hashlib.sha256(plan_bytes).hexdigest(), 'bytes': len(plan_bytes)}
    (inputs / 'exposures.json').write_bytes(plan_bytes)
    # The original pins remain historical records. Only this derived, local
    # contract binds the released rows and projection to the trainer.
    schedule_sha = rows.schedule_sha(plan)
    expected = arm | {
        'arm': arm['arm'] | {'projection_sha256': schedule_sha},
        'source_projection_sha256': plan_pin['sha256'],
        'plan_sha256': schedule_sha,
    }
    contract = dict(release='union-i', disclosure=recipe['disclosure'], mix=mix, expected=expected, plan=plan,
                    source_plan_pin=plan_pin, source_mix_pin=mix_pin, staged_mix_pin=staged_pin)
    (inputs / 'rl-contract.json').write_bytes(rows.wire(contract))
    return contract


def verify_tokens(config, base, staged, ids, placements):
    """Execute Halo's pinned batch-1 text preprocessing without loading weights."""
    import numpy as np
    from torch.utils.data import DataLoader
    from transformers import AutoConfig, GenerationConfig
    import yaml
    from halo.configs.sft import SFTScriptArguments
    from halo.data.collators.vlm import VLMDataCollator
    from halo.data.pipeline.coordinated_map import resolve_map_num_proc
    from halo.data.pipeline.vlm_rows import prepare_vlm_dataset
    from halo.data.sources.loading import _load_whole_dataset
    from halo.data.turn_markers import resolve_eos_token_ids
    from halo.model_loading.tokenizer_setup import (
        adopt_tokenizer_chat_template, configure_run_tokenizer, load_processing_class,
        mark_processor_rendered_rows, resolve_tokenizer,
    )

    config_fields = yaml.safe_load(config.read_text(encoding='utf-8'))
    dataset = staged.as_posix()
    args = SFTScriptArguments(**{k: v for k, v in config_fields.items()
                                  if k in SFTScriptArguments.__dataclass_fields__})
    args.dataset = [dataset]
    max_length = config_fields['max_length']
    rows.need(args.train_on_completions_only and not config_fields['packing'] and args.test_size is None,
              'unexpected config for text completion verification')
    processor = load_processing_class(str(base))
    tokenizer = resolve_tokenizer(processor)
    mark_processor_rendered_rows(tokenizer)
    tokenizer = configure_run_tokenizer(args, None, tokenizer, max_length, embeddings_sharded=lambda _: False)
    adopt_tokenizer_chat_template(processor)
    rows.need(type(processor).__name__ == 'Gemma4Processor' and tokenizer is processor.tokenizer and
              tokenizer.pad_token == '<pad>', 'unexpected processor or padding')
    model_config = AutoConfig.from_pretrained(base, local_files_only=True)
    generation_config = GenerationConfig.from_pretrained(base, local_files_only=True)
    eos = resolve_eos_token_ids(tokenizer, model_config, generation_config)
    data = _load_whole_dataset(dataset, args.test_size, placeholder_test=True)
    rows.need(list(data['train'][rows.ROW_ID]) == ids, 'Halo reader changed row identity or order')
    mapped = prepare_vlm_dataset(data, args, processor, tokenizer, max_length, resolve_map_num_proc(None),
                                 eos_token_ids=eos, keep=(rows.ROW_ID,), desc='Preparing released dataset')['train']
    rows.need(list(mapped[rows.ROW_ID]) == ids and 'source' not in mapped.column_names,
              'Halo mapper changed row order or kept source metadata')
    render = VLMDataCollator(processor, tokenizer, max_length,
                             response_prompt_template=args.assistant_message_template,
                             train_on_completions_only=args.train_on_completions_only,
                             model_config=model_config, generation_config=generation_config)

    def collate(features):
        row_id = features[0].pop(rows.ROW_ID)
        return row_id, render(features)

    loader = DataLoader(mapped, batch_size=1, num_workers=0,
                        sampler=[p['row_index'] for p in placements], collate_fn=collate)
    for placement, (row_id, batch) in zip(placements, loader, strict=True):
        token_ids, labels = batch['input_ids'], batch['labels']
        position = f"update {placement['update']}, slot {placement['slot']}"
        completion_mask = labels.ne(-100)
        denominator = completion_mask[:, 1:].sum().item()
        rows.need(row_id == ids[placement['row_index']] and token_ids.device.type == 'cpu' and
                  token_ids.shape == labels.shape and token_ids.shape[0] == 1 and
                  token_ids.shape[1] <= max_length and 'pixel_values' not in batch and
                  denominator > 0, f'invalid rendered batch at {position}')
        fields = {name: batch[name] for name in ('input_ids', 'attention_mask', 'labels', 'mm_token_type_ids')}
        fields['completion_mask'] = completion_mask
        hashes = {}
        for name, tensor in fields.items():
            array = tensor.detach().contiguous().numpy()
            dtype = array.dtype.newbyteorder('<')
            digest = hashlib.sha256(json.dumps([dtype.str, array.shape], separators=(',', ':')).encode('ascii') + b'\n')
            digest.update(memoryview(np.asarray(array, dtype=dtype, order='C')).cast('B'))
            hashes[name] = digest.hexdigest()
        hashes['shifted_denominator'] = hashlib.sha256(struct.pack('<Q', denominator)).hexdigest()
        rows.need(hashlib.sha256(rows.wire(hashes)).hexdigest() == placement['token_sha256'],
                  f'token SHA-256 differs at {position}')
    return len(placements)
