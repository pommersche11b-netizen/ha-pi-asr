You are the lead engineer. Implement the project in /home/dennis/ha-parakeet-stt exactly as specified.
Read SPEC.md and BUILD_PLAN.md in that directory first. Reference code (read-only) is in ref/homeassistant-moonshine-addons/.

Execute BUILD_PLAN.md phases 0 through 4 in order, respecting each gate.
Use delegate_task subagents for the parallel worker tasks (Phase 1: W1, W2, W3 in parallel; Phase 3: W4, W5 in parallel).
Give each subagent: the absolute work dir, the exact files it owns, the relevant SPEC sections pasted in, the interfaces it must honour, and the instruction to run its own tests.
Do Phase 0, 2 and 4 yourself (or one subagent each), and verify every gate yourself by running the commands — never trust a subagent's claim of success.

Hard rules:
- Only write inside /home/dennis/ha-parakeet-stt (never ref/). Do not touch ~/.hermes, ~/.t3, ~/t3-aura, or any running service/container you did not start.
- Use Python 3.11 (/home/dennis/.local/bin/python3.11 or `uv venv -p 3.11 .venv`).
- Only kill/remove containers and processes you started, by the ID you captured.
- Do not push anywhere, do not create GitHub repos, do not publish images.
- Commit to the local git repo after each green gate (conventional commit messages).
- If something in the spec is wrong (e.g. a sherpa-onnx API name), fix the code to match reality and note it in notes/deviations.md.

When finished, write notes/REPORT.md: per phase status, exact test/build commands and their results, x86 benchmark numbers, arm64 status, deviations, and anything the user must do on the Raspberry Pi. Then print a short summary.
