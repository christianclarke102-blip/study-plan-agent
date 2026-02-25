import re
from pathlib import Path
from typing import Tuple

from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage


FILENAME = "induction_plan.txt"


SYSTEM = """You are a helpful study assistant.
Write clear, structured study plans with lots of practice.
When asked, include explicit practice problems phrased as tasks (e.g., "Prove...", "Show that...", "Compute...", "Use induction to...").
Avoid extra commentary; be direct and organized.
"""


def write_file(filename: str, content: str) -> str:
    Path(filename).write_text(content, encoding="utf-8")
    return f"OK: wrote {len(content)} characters to {filename}"


def read_file(filename: str) -> str:
    return Path(filename).read_text(encoding="utf-8")


def count_practice_problems(text: str) -> int:
    """
    Count practice problems using a simple heuristic.
    We count lines that look like problems:
    - start with "Problem"
    - or start with a number like "1." / "1)"
    - or start with "-" and contain "prove/show/compute/induction"
    """
    count = 0
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        low = s.lower()
        if low.startswith("problem"):
            count += 1
        elif re.match(r"^\d+[\.\)]\s+", s):
            count += 1
        elif s.startswith("- ") and any(w in low for w in ["prove", "show", "compute", "induction", "evaluate", "derive"]):
            count += 1
    return count


def llm_call(llm: ChatOllama, prompt: str) -> str:
    resp = llm.invoke([SystemMessage(content=SYSTEM), HumanMessage(content=prompt)])
    return (resp.content or "").strip()


def generate_initial_plan(llm: ChatOllama) -> str:
    prompt = (
        "Create a 7-day study plan for Proof by Induction.\n"
        "Requirements:\n"
        "- Each day must include: (1) what to learn, (2) what to do, (3) practice problems.\n"
        "- Include AT LEAST 12 distinct practice problems total across the week.\n"
        "- Label a dedicated section 'Practice Problems' and number the problems.\n"
        "- Keep it suitable for an undergraduate discrete math course.\n"
        "Output plain text."
    )
    return llm_call(llm, prompt)


def add_more_problems(llm: ChatOllama, existing_text: str, needed: int) -> str:
    prompt = (
        "You will be given an existing study plan.\n"
        f"Add {needed} NEW and DISTINCT practice problems (do not repeat).\n"
        "Append them to the existing 'Practice Problems' section (or create it if missing).\n"
        "Return the FULL UPDATED study plan text.\n\n"
        "=== EXISTING PLAN START ===\n"
        f"{existing_text}\n"
        "=== EXISTING PLAN END ==="
    )
    return llm_call(llm, prompt)


def summarize_final(llm: ChatOllama, final_text: str) -> str:
    prompt = (
        "Summarize the final saved study plan in 6-10 bullet points.\n"
        "Mention: main skills covered, how practice is distributed, and how many practice problems it contains.\n"
        "Use plain text.\n\n"
        "=== FINAL PLAN START ===\n"
        f"{final_text}\n"
        "=== FINAL PLAN END ==="
    )
    return llm_call(llm, prompt)


def ensure_min_problems(llm: ChatOllama, text: str, minimum: int = 10) -> Tuple[str, int]:
    problems = count_practice_problems(text)
    if problems >= minimum:
        return text, problems

    needed = max(0, minimum - problems) + 4  # add a cushion so we clear the threshold
    updated = add_more_problems(llm, text, needed=needed)
    problems2 = count_practice_problems(updated)
    return updated, problems2


def main():
    # Make sure Ollama is running and you have the model:
    #   ollama pull llama3
    llm = ChatOllama(model="llama3", temperature=0)

    # 1) Generate plan
    plan = generate_initial_plan(llm)

    # 2) Write to file
    print(write_file(FILENAME, plan))

    # 3) Read back
    saved = read_file(FILENAME)

    # 4) Check practice problems; improve if needed; rewrite
    improved, problem_count = ensure_min_problems(llm, saved, minimum=10)
    if improved != saved:
        print(write_file(FILENAME, improved))
        saved = improved

    # 5) Summarize what was saved
    summary = summarize_final(llm, saved)
    final_count = count_practice_problems(saved)

    print("\n=== FINAL RESPONSE ===\n")
    print(summary)
    print(f"\n(Practice problems counted: {final_count})")
    print(f"(Saved file: {FILENAME})")


if __name__ == "__main__":
    main()