# Evaluation notes

## Frozen configuration

- Model tag: `qwen3:4b-instruct-2507-q4_K_M`, served locally through Ollama.
- Generation: temperature `0`, one retrieved paragraph, unchanged Chinese system instruction in `app.py`.
- Retrieval: `jieba` tokenization, unique token overlap and two manual expansion rules.
- Corpus: 5 files, 15 labeled paragraphs.
- Development: 13 questions, including 11 with a known evidence paragraph.
- Separate test: 8 questions, including 6 with a known evidence paragraph.

Exact model hashes, Ollama versions and generation hardware were not recorded in the original CSVs. Results describe those saved runs. Retrieval was checked again using the packaged code and `jieba==0.42.1`; no additional model inference was performed during packaging.

## Metric definitions

**Hit@k:** the expected evidence ID appears among the top k retrieved paragraphs. Denominator: answerable questions only. Zero-score passages are excluded.

**Expected citation present:** the exact bracketed expected ID appears in the generated answer. Denominator: all answerable questions, including abstentions. This is not a factual correctness or entailment metric.

**Abstention on unsupported questions:** the generated answer contains `提供的资料不足以回答这个问题`. Denominator: questions labeled `insufficient_evidence`.

**Abstention on answerable questions:** the same phrase appears on a question labeled `answer`. Denominator: answerable questions. This measures end-to-end misses and does not attribute the cause to the generator.

**Manual semantic acceptance:** the main factual answer agrees with the reference, allowing different wording. Development q04 is accepted with a wording caveat: `sort()` returns `None`; saying it "does not return a value" is imprecise. No exact-string answer matching or model-as-judge scoring was used.

## Main test failure: t03

Question:

```text
直接用方括号访问字典里不存在的键会发生什么？
```

Expected evidence: `[03_dictionaries_p3]`, which explains that indexing a missing key raises `KeyError`.

Actual first result: `[03_dictionaries_p1]`, which explains dictionary keys and values but does not discuss missing-key access.

Saved model answer:

```text
提供的资料不足以回答这个问题。
```

The answer fails the end-to-end task because the full corpus contains the answer. However, the refusal is appropriate for the specific paragraph supplied to the model. The primary observed failure is retrieval. The expected passage appears at rank 3 in a retrieval-only check; this observation was not used to change the frozen generation setting of `top_k=1`.

## Citation omissions

The saved development answers cite the expected ID only for q04 and q12. The saved separate test answers cite the expected ID only for t05. Many factual answers are acceptable without satisfying the source-citation instruction. The software reports missing citations; it does not add citations that the model did not produce.

## Earlier context-size observation

During development, a paraphrase about appending log records received a correct answer with one paragraph and an unjustified refusal with additional paragraphs under one prompt. A stricter output-format prompt also produced an unjustified refusal on that question. These were exploratory observations, not a controlled benchmark across many questions. The earlier intermediate artifacts are excluded from this release package to keep the published evidence focused on the included final outputs.

## Interpretation

Development Hit@1 is 11/11; separate-test Hit@1 is 5/6. Both sets are small and use the same introductory-Python corpus. The test questions were not used to tune the released configuration before their first run, but they were written by the same development process. Neither result establishes broad robustness or suitability for production use.

Future changes based on these test errors would make this set development data for the changed system. A further evaluation would need new questions.
