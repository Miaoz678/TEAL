# TEAL mechanism and executable condition specification

The package includes an executable six-condition implementation and the prompt templates used by its runner under `code/teal_source/`. This specification describes the stages, the condition labels, and the boundary between note construction and closed-book answering.

## Inputs and roles

For each example, the runner receives source material `D`, an initial question `q0`, reference answers, and any transfer questions. The teacher can access `D`. During M2, a separate student questioner sees only the teacher's initial teaching script. The exam model receives the finalized note and one test question in a fresh request; it does not receive `D` or the teaching dialogue.

## Construction stages

1. **M1 — teaching script:** the teacher explains facts and relations from `D` relevant to `q0`. The prompt limits the script to 400 Chinese characters.
2. **M2 — factual clarification and cited answers:** the student uses only the script to ask up to four concrete factual questions. The teacher returns to `D`, answers each question, supplies the source wording, and briefly explains its relevance to `q0`.
3. **M3 — fact-first final note:** the teacher uses `D` and the teaching record to prepare a note capped at 512 `cl100k_base` tokens. It prioritizes concrete answer-related facts and their names, dates, numbers, and relations, then summarizes the reasoning and likely errors. The exam stage answers from this note alone.

## Six experimental conditions

| Condition | Construction rule |
|---|---|
| `TEAL` | M1 + M2 with source quotation requirement + M3. |
| `−M2` | M1 + M3; omit student factual questions and teacher answers. |
| `−M3` | M1 + M2 with source quotation requirement; finalize with a general summary prompt. |
| `−M1 −M2` | Omit teaching and clarification; create a fact-first note directly from `D`. |
| `−M1 −M2 −M3` | Omit all three modules; create an ordinary direct note from `D`. |
| `−QR` | Retain M1, M2, and M3, but remove the requirement to quote source wording in M2 answers. Answers remain based on `D` and retain the relevance explanation. |

All conditions use the same closed-book exam prompt, scoring code, and 512-token note cap where a note is produced. Transfer questions are answered independently from the note in fresh requests.

## Implementation map

- `run_seven.py`: command-line runner, input validation, per-item execution, checkpoints, and run manifest.
- `seven_conditions.py`: six-condition graph, call recording, notebook generation, and scoring aggregation.
- `seven_prompts.py` and `prompts.py`: condition-specific and shared literal prompt templates.
- `conditions.py`: token counting and note truncation helpers used by the runner.
- `llm_client.py`: asynchronous OpenAI-compatible client and explicitly synthetic mock client.
- `hotpot_eval.py`: answer normalization, extraction, EM, and F1 calculations.

The filenames retain the source module names used by the runner. The condition labels written to results are the six labels listed above. The module constants `CONDITIONS` and `COMPARISONS` define the run and pairwise comparison order.

## Running and reproducibility

From the package root, a no-API dry run can be started with:

```powershell
python code/teal_source/run_seven.py --items data/HotpotQA_4117/questions.jsonl --output work/teal_six_mock --mock
```

Mock outputs are synthetic and are not experimental observations. A real run requires the `openai` and `tiktoken` Python packages, an OpenAI-compatible endpoint, and `LLM_API_KEY`; `LLM_BASE_URL` selects the endpoint and `--teacher` / `--student` set model identifiers. The runner records the selected identifiers, configuration, source hashes, and item checkpoints in its output directory. API-served model snapshots and provider behavior can change, so a later live run may not reproduce archived raw answers exactly. The archived JSONL records remain the source for the reported runs.
