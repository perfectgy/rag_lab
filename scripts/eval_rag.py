import argparse
import json
from collections import defaultdict
from pathlib import Path

from src.configs.config import settings
from src.retrieval.bm25_retriever import bm25_search
from src.retrieval.hybrid import hybrid_search
from src.retrieval.rerank import llm_rerank
from src.vectorstore.retriever import vector_search


def load_questions(only_reviewed: bool = True) -> list[dict]:
    path = Path(settings.DATA_PROCESSED_DIR).parent / "eval" / "questions.json"
    if not path.exists():
        raise FileNotFoundError(
            f"未找到 {path}。请先运行 make_eval_candidates 并人工审核后，"
            "将 questions_candidates.json 复制/改名为 questions.json，"
            "并把确认过的条目 reviewed 改为 true。"
        )

    data = json.loads(path.read_text(encoding="utf-8"))
    if only_reviewed:
        before = len(data)
        data = [x for x in data if x.get("reviewed") is True]
        print(f"[eval] loaded {before} questions, reviewed={len(data)}")
    else:
        print(f"[eval] loaded {len(data)} questions (including unreviewed)")
    return data


def is_hit(hits: list[dict], item: dict) -> bool:
    """优先用 gold_chunk_ids；没有则用 gold_page/keywords 回退。"""
    if not hits:
        return False

    gold_ids = set(item.get("gold_chunk_ids") or [])
    if gold_ids:
        hit_ids = {h.get("chunk_id") for h in hits}
        return bool(gold_ids & hit_ids)

    gold_page = item.get("gold_page")
    keywords = item.get("expected_keywords") or []
    for h in hits:
        page_ok = gold_page is not None and h.get("page") == gold_page
        text = h.get("text", "")
        kw_ok = bool(keywords) and all(k in text for k in keywords)
        if page_ok or kw_ok:
            return True
    return False


def recall_at_k(hits: list[dict], item: dict, k: int) -> float:
    return 1.0 if is_hit(hits[:k], item) else 0.0


def top1_hit(hits: list[dict], item: dict) -> float:
    return 1.0 if is_hit(hits[:1], item) else 0.0


def mrr(hits: list[dict], item: dict) -> float:
    for rank, h in enumerate(hits, start=1):
        if is_hit([h], item):
            return 1.0 / rank
    return 0.0


def is_refusal(answer: str) -> bool:
    text = (answer or "").strip()
    if not text:
        return True
    keywords = (
        "未找到", "没有找到", "未提及", "未说明", "没有相关内容",
        "手册中未", "无法回答", "无法确定", "没有足够信息", "不包含",
    )
    return any(k in text for k in keywords)


def evaluate_recall(questions: list[dict]) -> dict:
    methods = {
        "vector": lambda q: vector_search(q, top_k=5),
        "bm25": lambda q: bm25_search(q, top_k=5),
        "hybrid": lambda q: hybrid_search(q, top_k=5),
        "hybrid+rerank": lambda q: llm_rerank(q, hybrid_search(q, top_k=10), top_n=5)[:5],
    }

    stats = {
        name: {
            "recall5_sum": 0.0,
            "top1_sum": 0.0,
            "mrr_sum": 0.0,
            "count": 0,
            "by_type": defaultdict(lambda: {"n": 0, "recall5": 0.0, "top1": 0.0, "mrr": 0.0}),
        }
        for name in methods
    }

    answerable = [q for q in questions if q.get("answerable", True)]
    print(f"[eval] answerable={len(answerable)}")

    for item in answerable:
        q = item["question"]
        qtype = item.get("type", "unknown")

        # 避免重复调用：先算一次 vector/bm25/hybrid
        vec_hits = vector_search(q, top_k=5)
        bm25_hits = bm25_search(q, top_k=5)
        hybrid_hits = hybrid_search(q, top_k=10)

        results = {
            "vector": vec_hits[:5],
            "bm25": bm25_hits[:5],
            "hybrid": hybrid_hits[:5],
            "hybrid+rerank": llm_rerank(q, hybrid_hits, top_n=5)[:5],
        }

        for name, hits in results.items():
            r5 = recall_at_k(hits, item, 5)
            t1 = top1_hit(hits, item)
            rr = mrr(hits, item)

            s = stats[name]
            s["recall5_sum"] += r5
            s["top1_sum"] += t1
            s["mrr_sum"] += rr
            s["count"] += 1

            bt = s["by_type"][qtype]
            bt["n"] += 1
            bt["recall5"] += r5
            bt["top1"] += t1
            bt["mrr"] += rr

    summary = {}
    for name, s in stats.items():
        n = s["count"] or 1
        summary[name] = {
            "Recall@5": s["recall5_sum"] / n,
            "Top1": s["top1_sum"] / n,
            "MRR": s["mrr_sum"] / n,
            "count": s["count"],
            "by_type": {
                t: {
                    "n": v["n"],
                    "Recall@5": v["recall5"] / (v["n"] or 1),
                    "Top1": v["top1"] / (v["n"] or 1),
                    "MRR": v["mrr"] / (v["n"] or 1),
                }
                for t, v in s["by_type"].items()
            },
        }
    return summary


def evaluate_refusal(questions: list[dict]) -> dict:
    from src.rag.pipeline import rag_answer

    unans = [q for q in questions if q.get("answerable") is False]
    if not unans:
        return {"count": 0, "refusal_rate": None, "details": []}

    print(f"[eval] unanswerable={len(unans)}，调用 rag_answer 测拒答（会消耗 LLM）...")
    details = []
    ok = 0
    for item in unans:
        res = rag_answer(item["question"])
        refused = is_refusal(res.get("answer", ""))
        if refused:
            ok += 1
        details.append({
            "question": item["question"],
            "refused": refused,
            "answer_preview": (res.get("answer") or "")[:120],
        })

    return {
        "count": len(unans),
        "refusal_rate": ok / len(unans),
        "details": details,
    }


def print_summary(summary: dict):
    print("\n=== Recall / Top1 / MRR（answerable）===")
    for name, s in summary.items():
        print(
            f"{name:15s} Recall@5={s['Recall@5']:.3f} "
            f"Top1={s['Top1']:.3f} MRR={s['MRR']:.3f} n={s['count']}"
        )
        for t, v in sorted(s["by_type"].items()):
            print(
                f"    [{t:12s}] n={v['n']:2d} "
                f"Recall@5={v['Recall@5']:.3f} Top1={v['Top1']:.3f} MRR={v['MRR']:.3f}"
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--include-unreviewed", action="store_true")
    parser.add_argument("--with-refusal", action="store_true", help="调用 rag_answer 测无答案拒答，会消耗 LLM")
    args = parser.parse_args()

    questions = load_questions(only_reviewed=not args.include_unreviewed)
    if not questions:
        print("没有可评测的问题。请先人工审核 questions.json 并把 reviewed 改为 true。")
        return

    summary = evaluate_recall(questions)
    print_summary(summary)

    if args.with_refusal:
        refusal = evaluate_refusal(questions)
        print("\n=== 无答案拒答 ===")
        if refusal["count"] == 0:
            print("没有 unanswerable 样本。")
        else:
            print(f"count={refusal['count']} refusal_rate={refusal['refusal_rate']:.3f}")
            for d in refusal["details"]:
                print(f"- refused={d['refused']} | {d['question']} | {d['answer_preview']}")

    out_dir = Path(settings.DATA_PROCESSED_DIR).parent / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "eval_report.json"
    report_path.write_text(
        json.dumps({"recall": summary}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n报告已写入 {report_path}")


if __name__ == "__main__":
    main()