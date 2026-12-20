"""
End-to-end online flow:

 question -> [1] query understanding (Gemini) -> [2] metadata filter -> [3] dense + BM25
          -> [4] RRF -> [5] cross-encoder rerank -> [6] context build -> [7] Gemini grounded answer
          -> [8] validation -> answer + citations   OR   ticket + escalation
"""
import time

import config as C
from database.db import DB
from generation.answer import generate_answer
from generation.query_understanding import understand_query
from generation.response_validator import validate
from retrieval.bm25_search import BM25Index
from retrieval.context_builder import build_context, expand_with_siblings
from retrieval.dense_search import get_collection
from retrieval.hybrid_search import HybridRetriever
from retrieval.store import ChunkStore

OUT_OF_SCOPE_MSG = ("I can help with IT troubleshooting (Windows, networking, email, VPN, updates, etc.). "
                    "Please describe the technical problem you are facing.")


class RAGPipeline:
    def __init__(self, embedder=None, reranker=None, llm=None, db=None, collection=None, bm25=None, store=None):
        if embedder is None:
            from retrieval.embedder import Embedder
            embedder = Embedder()
        if reranker is None:
            from retrieval.reranker import Reranker
            reranker = Reranker()
        if llm is None:
            from generation.llm import GeminiClient
            llm = GeminiClient()
        self.llm, self.reranker, self.db = llm, reranker, db or DB()
        self.store = store or ChunkStore(C.CHUNKS_PATH)
        self.bm25 = bm25 or BM25Index.load(C.BM25_PATH)
        self.retriever = HybridRetriever(collection or get_collection(), embedder, self.bm25, self.store)
        self.products = self.store.products()
        self.issue_types = self.store.issue_types()

    # ------------------------------------------------------------------ retrieval only (used by evaluation too)
    def search(self, question, role="employee", mode="hybrid", use_filter=True, use_rerank=True,
               qu=None, rerank_n=8):
        allowed = C.ROLE_ACCESS.get(role, ["public"])
        qu = qu or {"rewritten_query": question, "product": None, "issue_type": None}
        query = qu["rewritten_query"]
        fused, info = self.retriever.retrieve(query, allowed, qu["product"] if use_filter else None,
                                              qu["issue_type"] if use_filter else None, mode=mode)
        if use_rerank and fused:
            cands = [(cid, self.store.get(cid)["text"]) for cid, _ in fused]
            ranked = self.reranker.rerank(query, cands, rerank_n)
        else:
            ranked = fused[:rerank_n]
        return ranked, info

    # ------------------------------------------------------------------ full flow
    def ask(self, question, username="anonymous", role="employee", history=None):
        t0, timings = time.time(), {}

        def tick(name, since):
            timings[name] = round((time.time() - since) * 1000, 1)
            return time.time()

        t = time.time()
        qu = understand_query(self.llm, question, self.products, self.issue_types, history)
        t = tick("query_understanding_ms", t)

        if qu["intent"] != "troubleshooting":
            return self._finish(username, question, "out_of_scope", "not_an_it_question",
                                OUT_OF_SCOPE_MSG, [], timings, t0, qu)

        ranked, info = self.search(question, role, qu=qu)
        t = tick("retrieval_and_rerank_ms", t)
        if not ranked:
            return self._escalate(username, role, question, "no_results", [], timings, t0, qu)

        top_score = ranked[0][1]
        expanded = expand_with_siblings(self.store, ranked)
        context, sources = build_context(self.store, expanded, max_per_doc=6, max_sources=8)
        t = tick("context_ms", t)

        gen = generate_answer(self.llm, question, qu["rewritten_query"], context)
        t = tick("generation_ms", t)

        ok, reason, warnings = validate(gen, sources, top_score)
        if not ok:
            return self._escalate(username, role, question, reason, sources, timings, t0, qu, gen)

        # keep only the sources that are actually cited
        cited = set(gen["citations"]) | {s["id"] for s in sources if f"[{s['id']}]" in gen["answer"]}
        used = [s for s in sources if s["id"] in cited]
        return self._finish(username, question, "answered", "ok", gen["answer"], used, timings, t0, qu,
                            confidence=gen["confidence"], warnings=warnings, retrieval=info)

    # ------------------------------------------------------------------ helpers
    def _escalate(self, username, role, question, reason, sources, timings, t0, qu, gen=None):
        tid = self.db.create_ticket(username, role, question, reason, sources)
        msg = ("I couldn't find a reliable answer in the knowledge base, so I created ticket "
               f"#{tid} for an IT engineer. They will follow up with you.")
        return self._finish(username, question, "escalated", reason, msg, sources, timings, t0, qu,
                            ticket_id=tid, confidence=(gen or {}).get("confidence", 0.0))

    def _finish(self, username, question, status, reason, answer, sources, timings, t0, qu,
                confidence=0.0, warnings=None, ticket_id=None, retrieval=None):
        total = round((time.time() - t0) * 1000, 1)
        qid = self.db.log_query(username, question, status, reason, answer, sources, timings, total, ticket_id)
        return {"query_id": qid, "status": status, "reason": reason, "answer": answer, "sources": sources,
                "confidence": confidence, "warnings": warnings or [], "ticket_id": ticket_id,
                "rewritten_query": qu.get("rewritten_query"), "product_filter": qu.get("product"),
                "issue_type": qu.get("issue_type"), "retrieval": retrieval or {}, "timings": timings,
                "total_ms": total}

    def escalate_existing(self, query_id, username, role, note="user_requested_escalation"):
        q = self.db.get_query(query_id)
        if not q:
            return None
        if q["ticket_id"]:
            return q["ticket_id"]
        import json
        tid = self.db.create_ticket(username, role, q["question"], note, json.loads(q["sources"] or "[]"))
        self.db.set_query_ticket(query_id, tid)
        return tid
