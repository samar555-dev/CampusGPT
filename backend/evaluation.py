"""
evaluation.py
Step 8: Comparative evaluation of Pipeline A (Naive RAG) vs Pipeline B (Required Hybrid RAG)
over golden_test_set.csv.

Computes all five mandatory metrics fairly using identical indexed chunks,
identical embedding model, identical K=3, and identical LLM settings:
1. Hit Rate @ 3 (answerable questions)
2. Mean Reciprocal Rank (MRR) (answerable questions)
3. Answer Correctness (1.0 / 0.5 / 0.0 via LLM-as-judge, or deterministic fallback)
4. Faithfulness (1.0 / 0.5 / 0.0 evaluated strictly against retrieved chunks, excluding refused answers)
5. Refusal Rate (correct_refusals / total_unanswerable) + wrongful refusal tracking

Exports results.csv with one row per question per pipeline (48 rows for 24 questions).
"""

import csv
import json
import re
import time
from pathlib import Path

from backend.config import GOLDEN_TEST_SET_PATH, RESULTS_CSV_PATH, TOP_K
from backend.generation import call_llm, format_context, generate_grounded_answer, get_active_llm_info
from backend.retrieval import retrieve_hybrid, retrieve_naive


def load_golden_dataset(csv_path: Path = GOLDEN_TEST_SET_PATH) -> list[dict]:
    """Load golden_test_set.csv into a list of clean question dicts."""
    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ref_pages = [
                int(p.strip())
                for p in (row.get("reference_pages") or "").split(",")
                if p.strip().isdigit()
            ]
            rows.append(
                {
                    "question_id": row["question_id"].strip(),
                    "question": row["question"].strip(),
                    "reference_answer": row.get("reference_answer", "").strip(),
                    "reference_pages": ref_pages,
                    "reference_evidence": row.get("reference_evidence", "").strip(),
                    "should_refuse": row.get("should_refuse", "NO").strip().upper() == "YES",
                    "category": row.get("category", "").strip(),
                }
            )
    return rows


def _normalize_for_match(text: str) -> str:
    """Lowercase and normalize numbers/punctuation for evidence-to-chunk matching."""
    text = text.lower()
    text = text.replace(",", "")
    return " ".join(re.findall(r"[a-z0-9]+", text))


def find_relevant_chunk_ids(
    question_row: dict,
    chunks: list[dict],
) -> list[str]:
    """
    Determine ground-truth relevant chunk IDs by matching reference_evidence
    against the actual indexed chunks on reference_pages.
    Never treats page number alone as proof of chunk relevance.
    For refusal questions, returns [].
    """
    if question_row["should_refuse"]:
        return []

    evidence = question_row["reference_evidence"]
    ref_pages = set(question_row["reference_pages"])
    if not evidence or not ref_pages:
        return []

    evidence_tokens = set(_normalize_for_match(evidence).split())
    # Focus on informative tokens (>= 3 chars or digits)
    key_tokens = {t for t in evidence_tokens if len(t) >= 3 or t.isdigit()}

    candidate_chunks = [c for c in chunks if int(c["page"]) in ref_pages]
    matched = []

    # Check sentence/substring overlap on the reference page(s)
    for chunk in candidate_chunks:
        chunk_norm = _normalize_for_match(chunk["text"])
        chunk_tokens = set(chunk_norm.split())
        if not key_tokens:
            continue
        overlap_ratio = len(key_tokens & chunk_tokens) / len(key_tokens)
        if overlap_ratio >= 0.45:
            matched.append(chunk["id"])

    # If evidence spans two chunks on the reference page, pick chunks contributing >= 25% of evidence tokens
    if not matched:
        scored = []
        for chunk in candidate_chunks:
            chunk_tokens = set(_normalize_for_match(chunk["text"]).split())
            overlap = len(key_tokens & chunk_tokens) / len(key_tokens) if key_tokens else 0.0
            scored.append((overlap, chunk["id"]))
        scored.sort(reverse=True)
        matched = [cid for score, cid in scored if score >= 0.25]
        if not matched and scored and scored[0][0] > 0:
            matched = [scored[0][1]]

    return matched


def _parse_judge_score(raw_text: str) -> tuple[float | None, str]:
    """Extract JSON {"score": 1.0|0.5|0.0, "reason": "..."} from LLM judge output."""
    try:
        match = re.search(r"\{.*\}", raw_text, flags=re.DOTALL)
        if match:
            data = json.loads(match.group(0))
            val = float(data["score"])
            if val >= 0.75:
                score = 1.0
            elif val >= 0.25:
                score = 0.5
            else:
                score = 0.0
            return score, str(data.get("reason", "")).strip()
    except Exception:
        pass

    # Fallback regex if JSON formatting was imperfect
    num_match = re.search(r"\b(1\.0|0\.5|0\.0|1|0)\b", raw_text)
    if num_match:
        val = float(num_match.group(1))
        return (1.0 if val >= 0.75 else (0.5 if val >= 0.25 else 0.0)), raw_text[:120]
    return None, "Could not parse judge output"


def _deterministic_correctness(generated: str, reference: str) -> tuple[float, str]:
    """
    Deterministic fallback correctness scorer used ONLY when no LLM is available.
    Checks key numbers and content-word overlap against the reference answer.
    """
    ref_nums = set(re.findall(r"\d+(?:\.\d+)?", reference.replace(",", "")))
    gen_nums = set(re.findall(r"\d+(?:\.\d+)?", generated.replace(",", "")))

    stop = {"the", "and", "for", "with", "that", "from", "are", "was", "you", "can", "per", "may"}
    ref_words = {w for w in re.findall(r"[a-z]+", reference.lower()) if len(w) > 2 and w not in stop}
    gen_words = {w for w in re.findall(r"[a-z]+", generated.lower()) if len(w) > 2 and w not in stop}

    word_recall = len(ref_words & gen_words) / len(ref_words) if ref_words else 0.0
    num_recall = len(ref_nums & gen_nums) / len(ref_nums) if ref_nums else 1.0

    if num_recall == 1.0 and word_recall >= 0.55:
        return 1.0, f"Deterministic fallback (numbers={num_recall:.2f}, tokens={word_recall:.2f})"
    if (num_recall >= 0.5 and word_recall >= 0.35) or word_recall >= 0.45:
        return 0.5, f"Deterministic fallback (numbers={num_recall:.2f}, tokens={word_recall:.2f})"
    return 0.0, f"Deterministic fallback (numbers={num_recall:.2f}, tokens={word_recall:.2f})"


def _deterministic_faithfulness(generated: str, chunks: list[dict]) -> tuple[float, str]:
    """
    Deterministic fallback faithfulness scorer when no LLM is available.
    Verifies whether numbers and content words in the answer exist in retrieved chunks.
    """
    context_text = " ".join(c["text"] for c in chunks)
    ctx_nums = set(re.findall(r"\d+(?:\.\d+)?", context_text.replace(",", "")))
    gen_nums = set(re.findall(r"\d+(?:\.\d+)?", re.sub(r"\[Page\s+\d+\]", "", generated).replace(",", "")))

    ctx_words = set(re.findall(r"[a-z]+", context_text.lower()))
    gen_words = {w for w in re.findall(r"[a-z]+", generated.lower()) if len(w) > 3}

    num_ok = gen_nums.issubset(ctx_nums) if gen_nums else True
    word_support = len(gen_words & ctx_words) / len(gen_words) if gen_words else 1.0

    if num_ok and word_support >= 0.70:
        return 1.0, f"Deterministic fallback (word_support={word_support:.2f})"
    if word_support >= 0.45:
        return 0.5, f"Deterministic fallback (word_support={word_support:.2f})"
    return 0.0, f"Deterministic fallback (word_support={word_support:.2f})"


def evaluate_answer_correctness(
    question: str,
    reference_answer: str,
    generated_answer: str,
    actual_refusal: bool,
    llm_info: dict,
) -> tuple[float, str]:
    """
    Score Answer Correctness for an answerable question:
    - Wrongly refused -> 0.0 immediately.
    - Otherwise evaluate via LLM-as-judge (checking numerical values & policy rules explicitly).
    """
    if actual_refusal:
        return 0.0, "Wrongfully refused an answerable question"

    if not llm_info["is_genuine_llm"]:
        return _deterministic_correctness(generated_answer, reference_answer)

    judge_system = (
        "You are an impartial academic evaluator grading a student handbook RAG answer. "
        "Compare the Generated Answer against the Reference Answer. "
        "Check all numbers, deadlines, fees, and policy conditions carefully. "
        "Score 1.0 if fully correct and includes the key facts; "
        "0.5 if partially correct (missing a key detail or condition); "
        "0.0 if incorrect, contradictory, or uninformative. "
        'Reply ONLY with JSON: {"score": 1.0, "reason": "short explanation"}'
    )
    judge_user = (
        f"Question: {question}\n"
        f"Reference Answer: {reference_answer}\n"
        f"Generated Answer: {generated_answer}\n"
    )
    try:
        raw = call_llm(judge_system, judge_user, llm_info=llm_info)
        score, reason = _parse_judge_score(raw)
        if score is not None:
            return score, reason
    except Exception:
        pass
    return _deterministic_correctness(generated_answer, reference_answer)


def evaluate_faithfulness(
    question: str,
    generated_answer: str,
    retrieved_chunks: list[dict],
    actual_refusal: bool,
    llm_info: dict,
) -> tuple[float | None, str]:
    """
    Score Faithfulness strictly against the retrieved chunks (NOT the reference answer).
    - If an answerable question was wrongfully refused, return None (undefined/excluded)
      so refused answers never receive a fake 1.0 faithfulness score.
    - Otherwise score 1.0 (all claims supported), 0.5 (some unsupported), 0.0 (major unsupported).
    """
    if actual_refusal:
        return None, "Undefined for refused answer (excluded from faithfulness mean)"

    if not llm_info["is_genuine_llm"]:
        return _deterministic_faithfulness(generated_answer, retrieved_chunks)

    context_str = format_context(retrieved_chunks)
    judge_system = (
        "You are an impartial faithfulness evaluator. "
        "Check whether every factual claim and page citation in the Generated Answer is "
        "directly supported by the Retrieved Context. Do NOT use outside knowledge. "
        "Score 1.0 if all factual claims are supported by the retrieved context; "
        "0.5 if most claims are supported but minor details are unsupported; "
        "0.0 if major claims are fabricated or unsupported. "
        'Reply ONLY with JSON: {"score": 1.0, "reason": "short explanation"}'
    )
    judge_user = (
        f"Retrieved Context:\n{context_str}\n\n"
        f"Question: {question}\n"
        f"Generated Answer: {generated_answer}\n"
    )
    try:
        raw = call_llm(judge_system, judge_user, llm_info=llm_info)
        score, reason = _parse_judge_score(raw)
        if score is not None:
            return score, reason
    except Exception:
        pass
    return _deterministic_faithfulness(generated_answer, retrieved_chunks)


def run_comparative_evaluation(
    chunks: list[dict],
    model,
    collection,
    bm25_index: dict,
    golden_path: Path = GOLDEN_TEST_SET_PATH,
    results_path: Path = RESULTS_CSV_PATH,
    top_k: int = TOP_K,
) -> dict:
    """
    Run both Naive RAG and Required Hybrid RAG on every question in golden_test_set.csv,
    compute all 5 mandatory metrics, export results.csv, and return structured summaries.
    """
    dataset = load_golden_dataset(golden_path)
    llm_info = get_active_llm_info()

    # Pre-compute ground-truth relevant chunk IDs for every golden question
    relevant_map = {
        row["question_id"]: find_relevant_chunk_ids(row, chunks)
        for row in dataset
    }

    pipelines = [
        ("Naive RAG", "naive"),
        ("Required (Hybrid)", "hybrid"),
    ]

    all_rows = []
    summaries = {}

    for pipeline_label, mode in pipelines:
        pipeline_rows = []
        for qrow in dataset:
            qid = qrow["question_id"]
            question = qrow["question"]
            should_refuse = qrow["should_refuse"]
            relevant_ids = relevant_map[qid]

            # 1. Retrieve top 3 chunks using the exact selected strategy
            if mode == "naive":
                ret = retrieve_naive(question, model, collection, top_k=top_k)
            else:
                ret = retrieve_hybrid(question, model, collection, bm25_index, top_k=top_k)

            # 2. Generate grounded answer using identical LLM settings
            gen = generate_grounded_answer(question, ret, llm_info=llm_info)

            retrieved_ids = [c["id"] for c in ret["chunks"]]
            retrieved_pages = [int(c["page"]) for c in ret["chunks"]]
            actual_refusal = bool(gen["refused"])

            # 3. Compute metrics (leaving undefined refusal metrics blank / None)
            if should_refuse:
                hit_at_3 = None
                reciprocal_rank = None
                correctness = None
                faithfulness = None
                correct_refusal = 1 if actual_refusal else 0
                eval_note = (
                    "Correctly refused out-of-scope query"
                    if actual_refusal
                    else "Failed to refuse out-of-scope query"
                )
            else:
                # Hit@3 and MRR based on genuinely matched relevant_chunk_ids
                relevant_set = set(relevant_ids)
                first_rel_rank = None
                for rank_idx, cid in enumerate(retrieved_ids, start=1):
                    if cid in relevant_set:
                        first_rel_rank = rank_idx
                        break

                hit_at_3 = 1 if first_rel_rank is not None else 0
                reciprocal_rank = (1.0 / first_rel_rank) if first_rel_rank is not None else 0.0

                correctness, corr_note = evaluate_answer_correctness(
                    question=question,
                    reference_answer=qrow["reference_answer"],
                    generated_answer=gen["answer"],
                    actual_refusal=actual_refusal,
                    llm_info=llm_info,
                )
                faithfulness, faith_note = evaluate_faithfulness(
                    question=question,
                    generated_answer=gen["answer"],
                    retrieved_chunks=ret["chunks"],
                    actual_refusal=actual_refusal,
                    llm_info=llm_info,
                )
                correct_refusal = None
                eval_note = f"Correctness: {corr_note} | Faithfulness: {faith_note}"

            ret_time = float(ret["retrieval_time_seconds"])
            gen_time = float(gen["generation_time_seconds"])
            total_time = ret_time + gen_time

            row_record = {
                "pipeline": pipeline_label,
                "question_id": qid,
                "question": question,
                "reference_answer": qrow["reference_answer"],
                "generated_answer": gen["answer"],
                "reference_pages": ",".join(str(p) for p in qrow["reference_pages"]),
                "relevant_chunk_ids": ",".join(relevant_ids),
                "retrieved_chunk_ids": ",".join(retrieved_ids),
                "retrieved_pages": ",".join(str(p) for p in retrieved_pages),
                "hit_at_3": "" if hit_at_3 is None else hit_at_3,
                "reciprocal_rank": "" if reciprocal_rank is None else round(reciprocal_rank, 4),
                "answer_correctness": "" if correctness is None else round(correctness, 2),
                "faithfulness": "" if faithfulness is None else round(faithfulness, 2),
                "expected_refusal": "YES" if should_refuse else "NO",
                "actual_refusal": "YES" if actual_refusal else "NO",
                "correct_refusal": "" if correct_refusal is None else correct_refusal,
                "retrieval_time_seconds": round(ret_time, 4),
                "generation_time_seconds": round(gen_time, 4),
                "total_time_seconds": round(total_time, 4),
                "evaluation_notes": eval_note,
            }
            pipeline_rows.append(row_record)
            all_rows.append(row_record)

        # Compute exact aggregate summary for this pipeline
        answerable_rows = [r for r in pipeline_rows if r["expected_refusal"] == "NO"]
        refusal_rows = [r for r in pipeline_rows if r["expected_refusal"] == "YES"]
        faith_rows = [r for r in answerable_rows if r["faithfulness"] != ""]

        n_ans = len(answerable_rows)
        n_ref = len(refusal_rows)

        hit_rate = sum(int(r["hit_at_3"]) for r in answerable_rows) / n_ans if n_ans else 0.0
        mrr = sum(float(r["reciprocal_rank"]) for r in answerable_rows) / n_ans if n_ans else 0.0
        avg_corr = sum(float(r["answer_correctness"]) for r in answerable_rows) / n_ans if n_ans else 0.0
        avg_faith = (
            sum(float(r["faithfulness"]) for r in faith_rows) / len(faith_rows)
            if faith_rows
            else 0.0
        )
        refusal_rate = sum(int(r["correct_refusal"]) for r in refusal_rows) / n_ref if n_ref else 0.0
        wrongful_refusals = sum(1 for r in answerable_rows if r["actual_refusal"] == "YES")
        missed_refusals = sum(1 for r in refusal_rows if r["actual_refusal"] == "NO")
        avg_ret_time = sum(float(r["retrieval_time_seconds"]) for r in pipeline_rows) / len(pipeline_rows)
        avg_gen_time = sum(float(r["generation_time_seconds"]) for r in pipeline_rows) / len(pipeline_rows)
        avg_total_time = sum(float(r["total_time_seconds"]) for r in pipeline_rows) / len(pipeline_rows)
        correctly_answered = sum(1 for r in answerable_rows if float(r["answer_correctness"]) >= 0.5)

        summaries[pipeline_label] = {
            "pipeline": pipeline_label,
            "answerable_count": n_ans,
            "unanswerable_count": n_ref,
            "hit_rate_at_3": round(hit_rate, 4),
            "mrr": round(mrr, 4),
            "answer_correctness": round(avg_corr, 4),
            "faithfulness": round(avg_faith, 4),
            "faithfulness_evaluated_count": len(faith_rows),
            "refusal_rate": round(refusal_rate, 4),
            "wrongful_refusals": wrongful_refusals,
            "answerable_refusal_rate": round(wrongful_refusals / n_ans, 4) if n_ans else 0.0,
            "missed_refusals": missed_refusals,
            "correctly_answered": correctly_answered,
            "avg_retrieval_time_seconds": round(avg_ret_time, 4),
            "avg_generation_time_seconds": round(avg_gen_time, 4),
            "avg_total_time_seconds": round(avg_total_time, 4),
        }

    # Export results.csv
    fieldnames = [
        "pipeline",
        "question_id",
        "question",
        "reference_answer",
        "generated_answer",
        "reference_pages",
        "relevant_chunk_ids",
        "retrieved_chunk_ids",
        "retrieved_pages",
        "hit_at_3",
        "reciprocal_rank",
        "answer_correctness",
        "faithfulness",
        "expected_refusal",
        "actual_refusal",
        "correct_refusal",
        "retrieval_time_seconds",
        "generation_time_seconds",
        "total_time_seconds",
        "evaluation_notes",
    ]
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    return {
        "rows": all_rows,
        "summaries": summaries,
        "results_path": str(results_path),
        "llm_info": llm_info,
    }


def print_step8_summary(eval_result: dict, total_run_seconds: float) -> None:
    """Print the required Step 8 per-question and aggregate evaluation summary."""
    rows = eval_result["rows"]
    summaries = eval_result["summaries"]

    print(f"========== STEP 8: EVALUATION (K = {TOP_K}) ==========")
    for pipeline_label in ["Naive RAG", "Required (Hybrid)"]:
        print(f"Pipeline: {pipeline_label}")
        print("ID | Hit@3 | RR | Correctness | Faithfulness | Refused")
        for r in rows:
            if r["pipeline"] != pipeline_label:
                continue
            h3 = str(r["hit_at_3"]) if r["hit_at_3"] != "" else "N/A"
            rr = f"{float(r['reciprocal_rank']):.2f}" if r["reciprocal_rank"] != "" else "N/A"
            corr = f"{float(r['answer_correctness']):.2f}" if r["answer_correctness"] != "" else "N/A"
            faith = f"{float(r['faithfulness']):.2f}" if r["faithfulness"] != "" else "N/A"
            print(f"{r['question_id']:>3} | {h3:>5} | {rr:>4} | {corr:>11} | {faith:>12} | {r['actual_refusal']}")
        print()

    print("---------- SUMMARY ----------")
    print("Pipeline | Hit@3 | MRR | Correctness | Faithfulness | Refusal rate")
    for pipeline_label in ["Naive RAG", "Required (Hybrid)"]:
        s = summaries[pipeline_label]
        print(
            f"{pipeline_label} | {s['hit_rate_at_3']:.4f} | {s['mrr']:.4f} | "
            f"{s['answer_correctness']:.4f} | {s['faithfulness']:.4f} | {s['refusal_rate']:.4f}"
        )

    naive_s = summaries["Naive RAG"]
    hyb_s = summaries["Required (Hybrid)"]
    print("Wrongly refused in-scope questions:")
    print(f"Naive: {naive_s['wrongful_refusals']} / {naive_s['answerable_count']} ({naive_s['answerable_refusal_rate']:.1%})")
    print(f"Required: {hyb_s['wrongful_refusals']} / {hyb_s['answerable_count']} ({hyb_s['answerable_refusal_rate']:.1%})")
    print("Average time per question:")
    print(
        f"Naive: {naive_s['avg_total_time_seconds']:.3f}s "
        f"(retrieval {naive_s['avg_retrieval_time_seconds']:.4f}s, "
        f"generation {naive_s['avg_generation_time_seconds']:.3f}s)"
    )
    print(
        f"Required: {hyb_s['avg_total_time_seconds']:.3f}s "
        f"(retrieval {hyb_s['avg_retrieval_time_seconds']:.4f}s, "
        f"generation {hyb_s['avg_generation_time_seconds']:.3f}s)"
    )
    print("Saved per-question results to results.csv")
    print(f"========== RUN COMPLETE: {total_run_seconds:.2f} s ==========")
