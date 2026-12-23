import argparse
import json
from collections import defaultdict
from pathlib import Path

from src.configs.config import settings
from src.retrieval.bm25_retriever import bm25_search
from src.retrieval.hybrid import rrf_fuse
from src.retrieval.rerank import llm_rerank
from src.vectorstore.retriever import vector_search

# 与 src/retrieval/hybrid.py 中 hybrid_search 默认值保持一致
RRF_K = 20
W_VEC = 0.4
W_BM25 = 0.6
POOL_K = 10
TOP_K = 5

METHOD_NAMES = ["vector", "bm25", "hybrid", "hybrid+rerank"]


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
        "未涉及", "无法从手册", "资料未涉及", "无法确认",
    )
    return any(k in text for k in keywords)


def evaluate_recall(questions: list[dict], skip_rerank: bool = False) -> dict:
    stats = {
        name: {
            "recall5_sum": 0.0,
            "top1_sum": 0.0,
            "mrr_sum": 0.0,
            "count": 0,
            "by_type": defaultdict(lambda: {"n": 0, "recall5": 0.0, "top1": 0.0, "mrr": 0.0}),
        }
        for name in METHOD_NAMES
    }

    answerable = [q for q in questions if q.get("answerable", True)]
    print(f"[eval] answerable={len(answerable)}")
    print(
        f"[eval] pool={POOL_K} top={TOP_K} rrf_k={RRF_K} "
        f"w_vec={W_VEC} w_bm25={W_BM25} skip_rerank={skip_rerank}"
    )

    for idx, item in enumerate(answerable, start=1):
        q = item["question"]
        qtype = item.get("type", "unknown")
        print(f"[eval] {idx}/{len(answerable)} type={qtype} q={q[:50]}")

        vec_pool = vector_search(q, top_k=POOL_K)
        bm25_pool = bm25_search(q, top_k=POOL_K)
        rrf_pool = rrf_fuse(
            [vec_pool, bm25_pool],
            k=RRF_K,
            top_k=POOL_K,
            weights=[W_VEC, W_BM25],
        )

        results = {
            "vector": vec_pool[:TOP_K],
            "bm25": bm25_pool[:TOP_K],
            "hybrid": rrf_pool[:TOP_K],
        }

        if skip_rerank:
            results["hybrid+rerank"] = results["hybrid"]
        else:
            results["hybrid+rerank"] = llm_rerank(
                q, rrf_pool, top_n=TOP_K
            )[:TOP_K]

        for name, hits in results.items():
            r5 = recall_at_k(hits, item, TOP_K)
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

    print(
        f"[eval] unanswerable={len(unans)}，调用 rag_answer 测拒答（会消耗 LLM）。"
        "注意：当前 is_refusal 是关键词粗筛，混合题应人工复核。"
    )

    details = []
    ok = 0
    for idx, item in enumerate(unans, start=1):
        q = item["question"]
        print(f"[eval] refusal {idx}/{len(unans)} q={q[:50]}")
        res = rag_answer(q)
        answer = res.get("answer") or ""
        refused = is_refusal(answer)
        if refused:
            ok += 1
        details.append({
            "question": q,
            "refused": refused,
            "answer": answer,
            "answer_preview": answer[:400],
        })

    return {
        "count": len(unans),
        "refusal_rate": ok / len(unans),
        "details": details,
    }


def print_summary(summary: dict):
    print("\n=== Recall / Top1 / MRR（answerable）===")
    for name in METHOD_NAMES:
        if name not in summary:
            continue
        s = summary[name]
        print(
            f"{name:15s} Recall@5={s['Recall@5']:.3f} "
            f"Top1={s['Top1']:.3f} MRR={s['MRR']:.3f} n={s['count']}"
        )
        for t, v in sorted(s["by_type"].items()):
            print(
                f"    [{t:12s}] n={v['n']:2d} "
                f"Recall@5={v['Recall@5']:.3f} "
                f"Top1={v['Top1']:.3f} MRR={v['MRR']:.3f}"
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--include-unreviewed",
        action="store_true",
        help="包含 reviewed=false 的候选问题",
    )
    parser.add_argument(
        "--skip-rerank",
        action="store_true",
        help="跳过 LLM rerank，只用 hybrid 结果，节省 token",
    )
    parser.add_argument(
        "--with-refusal",
        action="store_true",
        help="调用 rag_answer 测无答案拒答，会消耗 LLM",
    )
    args = parser.parse_args()

    questions = load_questions(only_reviewed=not args.include_unreviewed)
    if not questions:
        print("没有可评测的问题。请先人工审核 questions.json 并把 reviewed 改为 true。")
        return

    summary = evaluate_recall(questions, skip_rerank=args.skip_rerank)
    print_summary(summary)

    report = {
        "meta": {
            "pool_k": POOL_K,
            "top_k": TOP_K,
            "rrf_k": RRF_K,
            "w_vec": W_VEC,
            "w_bm25": W_BM25,
            "skip_rerank": args.skip_rerank,
        },
        "recall": summary,
    }

    if args.with_refusal:
        refusal = evaluate_refusal(questions)
        print("\n=== 无答案拒答（关键词粗筛）===")
        if refusal["count"] == 0:
            print("没有 unanswerable 样本。")
        else:
            print(
                f"count={refusal['count']} "
                f"refusal_rate={refusal['refusal_rate']:.3f}"
            )
            for d in refusal["details"]:
                print("-" * 60)
                print(f"refused={d['refused']}")
                print(f"Q: {d['question']}")
                print(f"A: {d['answer_preview']}...")
        report["refusal"] = refusal

    out_dir = Path(settings.DATA_PROCESSED_DIR).parent / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "eval_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n报告已写入 {report_path}")


if __name__ == "__main__":
    main()