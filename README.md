# Chinese Document QA

A small, local retrieval-augmented question-answering project for Chinese Python learning materials. It retrieves labeled passages, asks a pretrained Qwen model to answer from those passages, and checks whether cited passage IDs occur in the supplied context.

The project focuses on understanding and evaluating a complete retrieval-to-answer pipeline. It includes saved model outputs, separate development and test questions, and a documented retrieval failure.

## What it does

- Reads five Chinese teaching summaries containing 15 labeled paragraphs.
- Segments questions and passages with `jieba`.
- Ranks passages by unique token overlap, with a small set of manually written query-expansion rules.
- Sends the top passage and the original question to a local Qwen model through Ollama.
- Requests source citations and an explicit abstention when the evidence is insufficient.
- Evaluates retrieval, expected citation presence and the standard abstention phrase.

No model is trained or fine-tuned. The retriever is a lexical baseline; it does not use embeddings, a vector database or BM25.

## Quick start

Use Python 3.10 or newer. The original local runs used Python 3.10. Install [Ollama](https://ollama.com/download) separately.

In the project directory, install the Python dependency:

```sh
python -m pip install -r requirements.txt
```

Download the model used by the code:

```sh
ollama pull qwen3:4b-instruct-2507-q4_K_M
```

Keep Ollama running, with its local API available at `http://localhost:11434`. Then run:

```sh
python app.py
```

Example question:

```text
想保留文件原来的内容并在末尾继续写入，应该使用什么模式？
```

An acceptable answer recommends mode `"a"` and explains that it appends to the file. The requested citation is `[04_files_p2]`; the model may omit it. The application reports missing or unknown citation IDs rather than silently adding sources.

## Evaluate

### Retrieval only: no model calls

```sh
python evaluate.py --retrieval-only
python evaluate.py --questions questions_test.csv --retrieval-only
```

These commands report Hit@1, Hit@2 and Hit@3 on answerable questions. They do not overwrite saved answers.

### Generate and save answers

```sh
python evaluate.py
python evaluate.py --questions questions_test.csv --output test_answers.csv
```

The first command makes 13 sequential model calls and writes `evaluation_answers.csv`. The second makes 8 calls and writes `test_answers.csv`. Generation uses `top_k=1`; the separate retrieval checks use `k=1,2,3`.

Reference answers and expected evidence IDs are evaluation labels and are never sent to the model. A successful run replaces its selected output file. If generation fails before saving, the previous output remains available.

### Summarize saved outputs: no model calls

```sh
python summarize_results.py
python summarize_results.py --input test_answers.csv
```

All relative CSV paths are resolved from the directory containing the scripts.

## Results

The following describes the included saved outputs, not a large benchmark. Model generation was run locally by the project author. Retrieval and summary commands were checked again during packaging without rerunning Qwen.

| Metric | Development | Separate test |
| --- | --- | --- |
| Questions | 13: 11 answerable, 2 unsupported | 8: 6 answerable, 2 unsupported |
| Retrieval Hit@1 | 11/11 (100.0%) | 5/6 (83.3%) |
| Retrieval Hit@2 | 11/11 (100.0%) | 5/6 (83.3%) |
| Retrieval Hit@3 | 11/11 (100.0%) | 6/6 (100.0%) |
| Semantically acceptable answer, manual review | 11/11 (100.0%) | 5/6 (83.3%) |
| Expected citation present in answer | 2/11 (18.2%) | 1/6 (16.7%) |
| Standard abstention on unsupported questions | 2/2 (100.0%) | 2/2 (100.0%) |
| Standard abstention on answerable questions | 0/11 (0.0%) | 1/6 (16.7%) |

Manual review accepts equivalent wording and checks the main factual answer against the reference and supplied passage. Development question q04 has an imprecise phrase about `sort()` "not returning a value"; it correctly identifies the return as `None` and the in-place list change. The main answer was accepted with that wording caveat. Manual correctness is not computed by `summarize_results.py`.

The development questions were used while adjusting query expansion, prompt wording and context size. The separate test was authored after those adjustments, from the same small corpus. It is a small author-created check, not an external benchmark or evidence of broad generalization. See [RESULTS.md](RESULTS.md) for scoring definitions and the main failure case.

## How retrieval works

1. Lowercase and tokenize the text with `jieba`.
2. Remove a small stop-word set and non-alphanumeric tokens.
3. Add query tokens using two explicit expansion rules, for example mapping log-related words to `文件`.
4. Score each paragraph by the size of the intersection between its token set and the query token set.
5. Return up to `top_k` positive-scoring paragraphs. Equal scores preserve the loaded paragraph order.

The model receives the original question, not the expanded token set. Model settings are in `app.py`: `MODEL_NAME`, `OLLAMA_URL`, and `GENERATION_TOP_K`. The request uses temperature `0` and a 180-second timeout. Saved answers can still vary across environments or model versions; temperature zero is not a promise of universal reproducibility.

## Files

| File | Purpose |
| --- | --- |
| `app.py` | Shared functions and interactive QA |
| `evaluate.py` | CSV validation, retrieval evaluation and answer generation |
| `summarize_results.py` | Metrics from saved answers without inference |
| `documents/` | Five Chinese teaching summaries |
| `sources.json` | Source links and corpus provenance |
| `questions.csv` | Development questions and labels |
| `questions_test.csv` | Separate test questions and labels |
| `evaluation_answers.csv` | Saved development outputs and exact contexts |
| `test_answers.csv` | Saved test outputs and exact contexts |
| `RESULTS.md` | Scoring notes and error analysis |
| `requirements.txt` | Pinned Python dependency |

## Limitations

- Token matching misses some paraphrases. Query expansion rules were written manually and can introduce irrelevant tokens.
- A correct retrieved passage does not guarantee a correct answer or a source citation.
- Citation checking validates IDs, not whether the cited passage supports every claim.
- Abstention detection matches the exact phrase `提供的资料不足以回答这个问题`; differently worded refusals may be missed.
- End-to-end abstention on an answerable question can result from retrieval failure, not just generation failure.
- Interactive mode skips the model if no passage is retrieved. Evaluation deliberately sends empty context to measure model behavior in that case.
- The corpus is tiny and covers introductory Python. Multi-passage reasoning, conflicting sources and adversarial documents are not evaluated.

## Data and development notes

The documents are teaching summaries based on the [official Chinese Python tutorial](https://docs.python.org/zh-cn/3/tutorial/), not verbatim official documentation. Per-document links are recorded in `sources.json`. Questions and reference answers are manually authored educational examples.

This is an AI-assisted educational project developed step by step. It integrates an existing pretrained model and a transparent baseline retriever. It does not claim a new model architecture or retrieval algorithm.

## Troubleshooting

- **Cannot reach Ollama:** check that Ollama is running at `localhost:11434`.
- **Ollama HTTP error:** run `ollama list` and confirm the exact model tag above is installed.
- **Missing documents:** place `documents/` next to `app.py`.
- **CSV validation error:** retain the header and quote cells containing ASCII commas or double quotes.
- **Missing citations:** this is a measured model limitation; a correct factual answer can still fail the citation requirement.
