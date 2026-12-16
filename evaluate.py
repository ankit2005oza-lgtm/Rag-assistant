"""Retrieval check: is the right passage ranked first? Run: python evaluate.py (needs GEMINI_API_KEY)."""
import rag

CASES = [
    ("How many holidays can I take in a year?", "Leave policy"),
    ("When does the office close?", "Work hours"),
    ("How do I get my travel money back?", "Reimbursement"),
    ("How long before a new joiner is confirmed?", "Probation"),
    ("How much notice do I give before resigning?", "Notice period"),
    ("When do appraisals happen?", "Performance reviews"),
    ("Can the company pay for my online course?", "Learning budget"),
    ("What should I do if my laptop is stolen?", "Data security"),
]

def evaluate(store):
    hits = 0
    for question, expected in CASES:
        ok = store.search(question, k=1)[0][1].startswith(expected)
        hits += ok
        print("PASS" if ok else "FAIL", question)
    return hits / len(CASES)

if __name__ == "__main__":
    store = rag.VectorStore()
    with open("sample.txt", encoding="utf-8") as f:
        for line in f.read().splitlines()[1:]:  # one passage per line
            store.add("sample.txt", line)
    print(f"Hit@1: {evaluate(store):.0%}")
