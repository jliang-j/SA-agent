from sa_agent.core.trace import span
from sa_agent.skills.extract import run_extract
from sa_agent.skills.retrieve import run_retrieval
from sa_agent.skills.verify import run_verify


def run_research(vector_store, question: str, k: int = 3) -> dict:
    """顺序执行检索、提取和来源核验，保留原有返回结构。"""
    with span("research", question_len=len(question)):
        with span("retrieve"):
            retrieved = run_retrieval(vector_store=vector_store, question=question, k=k)
        with span("extract"):
            extracted = run_extract(retrieved)
        with span("verify"):
            verification = run_verify(extracted=extracted, retrieved=retrieved)

    return {
        "question": question,
        "retrieval": retrieved,
        "extraction": extracted,
        "verification": verification,
    }
