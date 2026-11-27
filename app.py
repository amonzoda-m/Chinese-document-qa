import json
import re
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import jieba


BASE_DIR = Path(__file__).resolve().parent
MODEL_NAME = "qwen3:4b-instruct-2507-q4_K_M"
OLLAMA_URL = "http://localhost:11434/api/chat"
GENERATION_TOP_K = 1
ABSTENTION_TEXT = "提供的资料不足以回答这个问题"


def tokenize(text):
    """Split text into unique tokens, excluding stop words."""
    stop_words = {"的", "了", "是", "在", "和", "吗", "什么", "如何", "应该"}
    tokens = set()

    for word in jieba.lcut(text.lower()):
        word = word.strip()

        if word.isalnum() and word not in stop_words:
            tokens.add(word)

    return tokens


def expand_query(question):
    """Expand the query using manually defined search rules."""
    tokens = tokenize(question)

    rules = [
        (("日志", "记录"), {"文件"}),
        (("不被", "不覆盖", "保留"), {"追加"}),
    ]

    for triggers, extra_words in rules:
        if any(trigger in question for trigger in triggers):
            tokens.update(extra_words)

    return tokens


def retrieve(question, paragraphs, top_k=3):
    """Return up to top_k paragraphs ranked by token overlap."""
    question_tokens = expand_query(question)
    results = []

    for paragraph in paragraphs:
        paragraph_tokens = tokenize(paragraph["text"])
        common_words = question_tokens & paragraph_tokens
        score = len(common_words)

        if score > 0:
            results.append((score, paragraph, common_words))

    results.sort(key=lambda item: item[0], reverse=True)
    return results[:top_k]


def ask_model(question, context):
    """Send the question and context to a local model through Ollama."""
    instructions = (
        "你是中文文档问答助手。"
        "请根据提供的资料回答问题，并引用支持答案的段落编号。"
        "问题可能使用与资料不同的表达方式，"
        "你可以根据资料进行合理推断，但不要补充资料未支持的事实。"
        "如果资料确实不足，请回答“提供的资料不足以回答这个问题”。"
        "请简洁回答。"
    )

    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": instructions},
            {
                "role": "user",
                "content": f"资料：\n{context}\n\n问题：{question}",
            },
        ],
        "stream": False,
        "options": {"temperature": 0},
    }
    request = Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )

    try:
        with urlopen(request, timeout=180) as response:
            result = json.load(response)
    except HTTPError as error:
        raise RuntimeError(
            f"Ollama returned HTTP {error.code}. Check that the model is installed: "
            f"ollama list (required: {MODEL_NAME})."
        ) from error
    except (TimeoutError, URLError) as error:
        raise RuntimeError(
            "Cannot reach Ollama or the request timed out. "
            "Check that Ollama is running at localhost:11434."
        ) from error
    except (ValueError, UnicodeError) as error:
        raise RuntimeError("Ollama returned an invalid JSON response.") from error

    if not isinstance(result, dict):
        raise RuntimeError("Ollama returned an unexpected response format.")
    message = result.get("message")
    if not isinstance(message, dict):
        raise RuntimeError("Ollama response does not contain a message.")
    answer = message.get("content")
    if not isinstance(answer, str) or not answer.strip():
        raise RuntimeError("Ollama returned an empty or invalid answer.")
    return answer


def load_paragraphs():
    """Load labeled paragraphs; fail clearly if the corpus is unavailable."""
    documents_folder = BASE_DIR / "documents"
    if not documents_folder.is_dir():
        raise ValueError(f"Documents folder not found: {documents_folder}")

    paragraphs = []
    seen_ids = set()
    for file_path in sorted(documents_folder.glob("*.txt")):
        text = file_path.read_text(encoding="utf-8-sig")
        for line in text.splitlines():
            match = re.match(r"^\[([^\]]+)\]\s*(.+)$", line)
            if match:
                paragraph_id = match.group(1)
                if paragraph_id in seen_ids:
                    raise ValueError(f"Duplicate paragraph ID: {paragraph_id}")
                seen_ids.add(paragraph_id)
                paragraphs.append({
                    "id": paragraph_id,
                    "text": match.group(2),
                    "source": file_path.name,
                })
    if not paragraphs:
        raise ValueError("No labeled paragraphs found in the documents folder.")
    return paragraphs


def build_context(results):
    """Build model context from retrieval results, without reference answers."""
    return "\n\n".join(
        f"[{paragraph['id']}] {paragraph['text']}"
        for score, paragraph, common_words in results
    )


def check_citations(answer, results):
    """Check citation IDs only; this does not verify factual correctness."""
    cited_ids = re.findall(r"\[([^\[\]\s]+)\]", answer)
    provided_ids = {paragraph["id"] for score, paragraph, words in results}
    if ABSTENTION_TEXT in answer:
        return (
            "The model reported insufficient information. "
            "A citation is not required for an abstention."
        )
    if not cited_ids:
        return "Citation check: no citation found."
    unknown_ids = set(cited_ids) - provided_ids
    if unknown_ids:
        return "Citation check: unknown IDs: " + ", ".join(sorted(unknown_ids))
    return (
        "Citation check: all cited IDs appear in the context. "
        "Manually verify that the cited passages support the answer."
    )


def main():
    try:
        paragraphs = load_paragraphs()
        print(f"Paragraphs loaded: {len(paragraphs)}")
        question = input("Enter a question in Chinese: ").strip()
        if not question:
            print("Please enter a non-empty question.")
            return 1
        results = retrieve(question, paragraphs, top_k=GENERATION_TOP_K)
        for score, paragraph, common_words in results:
            print(f"\nSource: {paragraph['id']}")
            print(f"Terms matched: {score}")
            print(f"Common terms: {', '.join(sorted(common_words))}")
            print(paragraph["text"])
        if not results:
            print("No paragraphs with matching terms were found. Model not called.")
            return 0
        print("\nThe model is generating a response...")
        answer = ask_model(question, build_context(results))
        print("\nAnswer:")
        print(answer)
        print("\n" + check_citations(answer, results))
        return 0
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Error: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
