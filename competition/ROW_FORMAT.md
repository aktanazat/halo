# SFT row format for the scripted CSTR teacher

All instruments, data and replays are simulated. No real hardware was used.

## Row file

Write JSONL: one complete episode per physical line, in UTF-8 without a BOM. Use exactly one LF byte (`0x0a`) after each row, including the last. No CRLF, blank lines, or pretty-printing across lines. Escape newlines inside strings with the JSON serializer. Freeze the exact bytes before hashing; the LF is part of the hash.

Use exactly these four top-level keys. This is the envelope used by the historical R3 CSTR training pack and checked by the R8 LF intake.

| Key | JSON type | Contents |
| --- | --- | --- |
| `prompt` | string | JSON-encoded array of messages for the entire episode, including the terminal assistant turn. Not an array at the outer level. |
| `tools` | string | JSON-encoded array of available tool definitions. Each entry is `{"type":"function","function":{"name":...,"description":...,"parameters":...}}`, with an object JSON Schema in `parameters`. |
| `images` | null | Use JSON `null` for text-only CSTR. |
| `source` | string | Stable producer label for the pack, matching the manifest. This is not a hash. |

## Messages and Gemma rendering

- Start with `system` instructions and a `user` task and instrument briefing. Both carry string `content`.
- An `assistant` tool turn has string `content` (use `""` if there is no text) and a `tool_calls` array. For CSTR use one call per turn: `{"id":"call_001","type":"function","function":{"name":"read_reactor_state","arguments":"{\"wait_s\":0}"}}`. The call ID must be unique within the episode. `arguments` is a JSON string encoding an object that matches the named tool schema.
- Follow a nonterminal call with a `tool` message: `name` matches the called function, `tool_call_id` matches the call ID, and `content` holds the simulator's reply serialized as a JSON string. Preserve the order of calls and replies.
- End the row with an `assistant` message containing a single `submit_result` call. The final message can also carry a short summary in `content`. Keep the submission reply in the replay receipt, not after the terminal assistant in `prompt`.
- Supply structured roles, calls and definitions, not a pre-rendered prompt. The trainer decodes `prompt` and `tools`, parses call arguments into objects for the pinned Gemma chat template, and renders the complete history with thinking and the generation prompt disabled. Do not insert turn markers, tool markers, BOS or EOS yourself. The terminal assistant turn is the completion target; earlier turns and tool replies are context.

## Admission and provenance

- Use TRAIN only, with integer seeds below 10 million. Aktan's CSTR allocation is `[7400000,7500000)`. Never use seeds from the evaluator's hidden seed band.
- Ship only rows whose native reward is exactly `1.0` on simulator replay. Do not round the score. Include a seed-list file for each rows file with one shipped seed per line, in row order.
- Keep provenance beside the rows, not as extra row keys. In the manifest identify the suite (`domain: cstr`), split (`train`), `source` label, and `generator` (deterministic code identity plus its full Git commit SHA). For each rows file record its filename, row count, and SHA-256 of the exact file bytes (the source-pack SHA). Bind each row in order to its integer `seed`, numeric native reward (`task_score`), and `sha256_including_lf` so the seed list and receipts can be checked against the bytes.
- Row text may come only from deterministic code or templates, stock Gemma, or stock Qwen. All other model output is prohibited anywhere in the row. Coding agents may write teacher code; their generated prose must not become row text.
- Drop the rows, seed lists, and manifest in the `rows` folder of `cstr_teacher`, under `lab_os_halo` in `projects`.

## Example

This is a deterministic format example, not a scored episode. The nested JSON strings (`prompt`, `tools`, each `arguments`, each tool reply) are shown expanded for reading; on disk they are strings, as described above. The toy readings and fit values are not training data.

```jsonl
{"images":null,"prompt":[{"role":"system","content":"Use simulator tools and submit your fit."},{"role":"user","content":"Identify the simulated stirred-tank parameters."},{"role":"assistant","content":"","tool_calls":[{"id":"call_001","type":"function","function":{"name":"read_reactor_state","arguments":{"wait_s":0}}}]},{"role":"tool","name":"read_reactor_state","tool_call_id":"call_001","content":{"ok":true,"step":0}},{"role":"assistant","content":"","tool_calls":[{"id":"call_002","type":"function","function":{"name":"submit_result","arguments":{"parameters":{"k0_s_inv":1,"Ea_J_mol":2,"dH_J_mol":-3},"evidence_steps":[0]}}}]}],"source":"cstr-scripted-aktan","tools":[{"type":"function","function":{"name":"read_reactor_state","description":"Read simulated reactor state.","parameters":{"type":"object","additionalProperties":false,"properties":{"wait_s":{"type":"number","minimum":0,"maximum":120,"default":0}},"required":[]}}},{"type":"function","function":{"name":"submit_result","description":"Submit the fit and supporting acquisition steps.","parameters":{"type":"object","additionalProperties":false,"properties":{"parameters":{"type":"object","additionalProperties":false,"properties":{"k0_s_inv":{"type":"number"},"Ea_J_mol":{"type":"number"},"dH_J_mol":{"type":"number"}},"required":["k0_s_inv","Ea_J_mol","dH_J_mol"]},"evidence_steps":{"type":"array","items":{"type":"integer"}}},"required":["parameters","evidence_steps"]}}}]}
```
