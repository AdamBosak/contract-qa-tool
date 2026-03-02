import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

from qa import retrieve_passages, answer_question_openai


NOT_FOUND_PHRASES = [
    "není uvedeno",
    "není v poskytnutých dokumentech",
    "v poskytnutých dokumentech to není uvedeno",
]

def check_expected_files(answer: str, expected_files: List[str]) -> bool:
    if not expected_files:
        return True
    cited = set(extract_cited_files(answer))
    # pass if any expected file is cited
    return any(f in cited for f in expected_files)

def extract_cited_files(answer: str) -> List[str]:
    """
    Extract filenames from citations like: [SomeFile.pdf, str. 3]
    Returns list of filenames as strings (as they appear in the answer).
    """
    files = []
    for m in re.finditer(r"\[([^,\]]+),\s*str\.\s*\d+\s*\]", answer, flags=re.IGNORECASE):
        files.append(m.group(1).strip())
    return files


def has_citation(answer: str) -> bool:
    return bool(re.search(r"\[.*?,\s*str\.\s*\d+\s*\]", answer, flags=re.IGNORECASE))


def contains_any_keyword(answer: str, keywords: List[str]) -> bool:
    a = answer.lower()
    return any(k.lower() in a for k in keywords)


def load_questions(path: Path) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def answer_looks_not_found(answer: str) -> bool:
    a = answer.lower()
    return any(p in a for p in NOT_FOUND_PHRASES)


def extract_cited_pages(answer: str) -> List[int]:
    """
    Extract pages from citations like: [filename, str. 3]
    Returns a list of ints found.
    """
    pages = []
    for m in re.finditer(r"\[.*?,\s*str\.\s*(\d+)\s*\]", answer, flags=re.IGNORECASE):
        pages.append(int(m.group(1)))
    return pages


def check_patterns(answer: str, patterns: List[str]) -> bool:
    for pat in patterns:
        if re.search(pat, answer, flags=re.IGNORECASE | re.DOTALL):
            return True
    return False


def check_expected_pages(answer: str, expected_pages: List[int]) -> bool:
    if not expected_pages:
        return True
    cited = set(extract_cited_pages(answer))
    # pass if any expected page is cited (we don't require all)
    return any(p in cited for p in expected_pages)


def run_one(qobj: Dict[str, Any], k: int, model_name: str) -> Dict[str, Any]:
    qid = qobj.get("id", "")
    question = qobj["question"]
    document = qobj.get("document")  # optional filename to restrict retrieval
    exp = qobj.get("expected", {})
    patterns = exp.get("must_match_any", [])
    expected_pages = exp.get("must_include_citation_pages", [])
    allow_not_found = bool(exp.get("allow_not_found", False))

    passages = retrieve_passages(question, k=k, document=document)
    result = answer_question_openai(question, passages, model_name=model_name)

    answer = result["answer"]
    must_include_citation = exp.get("must_include_citation", None)
    must_include_any_keywords = exp.get("must_include_any_keywords", [])
    must_cite_files = exp.get("must_cite_files", [])  # NEW
    sources = result["sources"]

    is_not_found = answer_looks_not_found(answer)

    # Generic checks
    citation_ok = True
    if must_include_citation is True:
        citation_ok = has_citation(answer)
    elif must_include_citation is False:
        citation_ok = not has_citation(answer)

    keywords_ok = True
    if must_include_any_keywords:
        keywords_ok = contains_any_keyword(answer, must_include_any_keywords)

    # Existing strict checks (if present)
    pattern_ok = check_patterns(answer, patterns) if patterns else True
    pages_ok = check_expected_pages(answer, expected_pages)
    files_ok = check_expected_files(answer, must_cite_files)

    if is_not_found and allow_not_found:
        ok = True
        reason = "Allowed NOT_FOUND"
    else:
        ok = pattern_ok and pages_ok and citation_ok and keywords_ok and files_ok
        reason_parts = []
        if not files_ok:
            reason_parts.append("wrong_or_missing_cited_file")
        if not pattern_ok:
            reason_parts.append("pattern_mismatch")
        if not pages_ok:
            reason_parts.append("missing_expected_citation_page")
        if not citation_ok:
            reason_parts.append("citation_check_failed")
        if not keywords_ok:
            reason_parts.append("keyword_check_failed")
        reason = "OK" if ok else ",".join(reason_parts)

    return {
        "id": qid,
        "question": question,
        "ok": ok,
        "reason": reason,
        "answer": answer,
        "cited_pages": extract_cited_pages(answer),
        "sources_used": sources,
        "cited_files": extract_cited_files(answer),
    }


def main():
    parser = argparse.ArgumentParser(description="Run a simple QA evaluation set.")
    parser.add_argument("--questions", type=str, default="eval/questions.json", help="Path to eval questions JSON")
    parser.add_argument("--out", type=str, default="eval/results.json", help="Where to write results JSON")
    parser.add_argument("--k", type=int, default=12, help="How many passages to retrieve before filtering")
    parser.add_argument("--model", type=str, default=None, help="OpenAI model name (defaults to OPENAI_MODEL env or gpt-5)")
    args = parser.parse_args()

    qpath = Path(args.questions)
    outpath = Path(args.out)

    questions = load_questions(qpath)

    results = []
    passed = 0

    model_name = args.model  # can be None

    for qobj in questions:
        r = run_one(qobj, k=args.k, model_name=model_name)
        results.append(r)
        if r["ok"]:
            passed += 1

        status = "PASS" if r["ok"] else "FAIL"
        print(f"[{status}] {r['id']}: {r['question']}")
        if not r["ok"]:
            print(f"  Reason: {r['reason']}")
            print(f"  Cited pages: {r['cited_pages']}")
            print(f"  Answer: {r['answer']}\n")

    outpath.parent.mkdir(parents=True, exist_ok=True)
    with open(outpath, "w", encoding="utf-8") as f:
        json.dump(
            {
                "summary": {"total": len(results), "passed": passed, "failed": len(results) - passed},
                "results": results,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print("\n---")
    print(f"Saved results to: {outpath}")
    print(f"Passed {passed}/{len(results)}")


if __name__ == "__main__":
    main()