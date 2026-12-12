# inference

Optional serving hooks, separate from the simulator. `tool_grammar.py` constrains Gemma 4 native tool calls with a request-local grammar, `tool_guard.py` validates OpenAI-style tool calls and allows one corrective turn, and the `vllm_*` modules plug the grammar and a raw-trace hook into vLLM 0.25.0. None of this is on the `eval_command.py` path.

All instruments, data and replays are simulated. No real hardware was used.
