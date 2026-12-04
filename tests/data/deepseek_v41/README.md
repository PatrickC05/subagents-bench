Encoder test cases 1-3 (1: thinking mode, tools, a tool call and its result; 2-3: chat mode, several turns, a
later system message and the latest_reminder role) from
huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017, `encoding/tests/` at revision
08c8657f02291e11b6f6b63e0e16014f8e748518 (MIT license). `tests/test_deepseek_v41.py` checks that
`subagents_bench/deepseek_v41.py` renders each `test_input_N.json` to exactly `test_output_N.txt`. Cases 4
(quick-instruction tasks) and 5 (images) are left out: the port has neither, and the harness sends neither.
