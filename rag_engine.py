"""
CampusOS EdgeAI — 100% On-Device Academic Intelligence Engine
Features:
  - Hardcoded localhost-only Ollama guard (Zero cloud egress, <4B open-source SLMs)
  - Hybrid Retrieval: Dense FAISS + Sparse BM25 with Reciprocal Rank Fusion (RRF)
  - Hallucination Firewall: Pre-Generation Retrieval Confidence Gate (<50ms refusal)
  - Post-Generation Claim Verifier: Sentence-by-sentence semantic faithfulness heatmap
  - Live Token Streaming with exact TTFT, Tokens/sec, CPU %, and Process + Ollama RAM telemetry
  - Visual PDF Page Renderer (pypdfium2) with graceful fallback
  - Coding Pro Copilot Modes: Strict Q&A, Grounded AI Quiz Generator, Curriculum Auditor
"""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from typing import Dict, Generator, List, Optional, Tuple

import faiss
import numpy as np
import psutil
import requests
from pypdf import PdfReader
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

try:
    import pypdfium2 as pdfium
    HAS_PDFIUM = True
except Exception:
    HAS_PDFIUM = False

ALLOWED_LOCAL_MODELS = {
    "qwen2.5:1.5b": {"params": "1.5B", "approx_ram_gb": 1.2, "note": "Ultra-fast on CPU-only laptops"},
    "qwen2.5:3b": {"params": "3.0B", "approx_ram_gb": 2.2, "note": "Balanced reasoning & speed"},
    "llama3.2:3b": {"params": "3.2B", "approx_ram_gb": 2.4, "note": "Strong instruction following"},
    "llama3.2:1b": {"params": "1.2B", "approx_ram_gb": 1.0, "note": "Minimal RAM edge SLM"},
    "phi3:mini": {"params": "3.8B", "approx_ram_gb": 2.6, "note": "High reasoning density (<4B)"},
}

LOCAL_OLLAMA_BASE = "http://127.0.0.1:11434"
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass
class Chunk:
    chunk_id: int
    page_num: int  # 1-indexed PDF page
    text: str


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float
    dense_sim: float
    bm25_score: float
    method: str


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9]+", text.lower())


def _split_sentences(text: str) -> List[str]:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\-\*\[])", cleaned)
    return [p.strip() for p in parts if len(p.strip()) >= 12]


def enforce_localhost(base_url: str) -> None:
    if not (base_url.startswith("http://127.0.0.1") or base_url.startswith("http://localhost")):
        raise PermissionError(
            "ZERO-EGRESS BLOCK: Non-local inference endpoint rejected. "
            "CampusOS EdgeAI only permits 127.0.0.1 / localhost."
        )


def get_system_telemetry() -> Dict[str, float]:
    """Live local hardware telemetry: Python app RSS, Ollama RSS, CPU %, total system RAM %."""
    proc = psutil.Process(os.getpid())
    app_rss_mb = proc.memory_info().rss / (1024 * 1024)

    ollama_rss_mb = 0.0
    for p in psutil.process_iter(["name", "memory_info"]):
        try:
            name = (p.info.get("name") or "").lower()
            if "ollama" in name:
                mem = p.info.get("memory_info")
                if mem:
                    ollama_rss_mb += mem.rss / (1024 * 1024)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue

    vm = psutil.virtual_memory()
    return {
        "app_ram_mb": round(app_rss_mb, 1),
        "ollama_ram_mb": round(ollama_rss_mb, 1),
        "total_local_ram_mb": round(app_rss_mb + ollama_rss_mb, 1),
        "system_ram_pct": round(vm.percent, 1),
        "cpu_pct": round(psutil.cpu_percent(interval=None), 1),
    }


def check_ollama_local(base_url: str = LOCAL_OLLAMA_BASE) -> Tuple[bool, List[str], str]:
    try:
        enforce_localhost(base_url)
        r = requests.get(f"{base_url}/api/tags", timeout=4)
        r.raise_for_status()
        models = [m["name"] for m in r.json().get("models", [])]
        return True, models, "Local Ollama Daemon Active (127.0.0.1 — Zero Cloud Egress)"
    except Exception as exc:
        return False, [], f"Local Ollama offline at {base_url}: {exc}"


def render_pdf_page_image(pdf_path: str, page_num: int, scale: float = 1.6):
    """Render a 1-indexed PDF page to a PIL Image completely offline using pypdfium2."""
    if not HAS_PDFIUM or not os.path.exists(pdf_path):
        return None
    try:
        doc = pdfium.PdfDocument(pdf_path)
        idx = max(0, min(page_num - 1, len(doc) - 1))
        page = doc[idx]
        bitmap = page.render(scale=scale)
        img = bitmap.to_pil()
        page.close()
        doc.close()
        return img
    except Exception:
        return None


class CampusOSEngine:
    """
    On-Device RAG Engine with:
      1. Dense FAISS baseline vs. Hybrid BM25 + FAISS (RRF)
      2. Hallucination Firewall (Pre-generation similarity gate)
      3. Post-Generation Sentence-Level Claim Verification (Faithfulness Score)
      4. Streaming local SLM inference + exact hardware telemetry
    """

    def __init__(
        self,
        pdf_path: str,
        chunk_size: int = 700,
        chunk_overlap: int = 120,
        embed_model_name: str = EMBED_MODEL_NAME,
    ):
        self.pdf_path = pdf_path
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.embed_model_name = embed_model_name

        self.num_pages: int = 0
        self.chunks: List[Chunk] = []
        self.embedder: Optional[SentenceTransformer] = None
        self.faiss_index: Optional[faiss.IndexFlatIP] = None
        self.chunk_embeddings: Optional[np.ndarray] = None
        self.bm25: Optional[BM25Okapi] = None

    def build_index(self) -> Dict[str, float]:
        t0 = time.perf_counter()
        reader = PdfReader(self.pdf_path)
        self.num_pages = len(reader.pages)

        chunks: List[Chunk] = []
        cid = 0
        for idx, page in enumerate(reader.pages):
            raw_text = page.extract_text() or ""
            cleaned = re.sub(r"\s+", " ", raw_text).strip()
            if not cleaned:
                continue
            start = 0
            step = max(1, self.chunk_size - self.chunk_overlap)
            while start < len(cleaned):
                piece = cleaned[start : start + self.chunk_size].strip()
                if len(piece) >= 40:
                    chunks.append(Chunk(chunk_id=cid, page_num=idx + 1, text=piece))
                    cid += 1
                if start + self.chunk_size >= len(cleaned):
                    break
                start += step

        self.chunks = chunks
        if not self.chunks:
            raise ValueError("No extractable text found in the PDF.")

        self.embedder = SentenceTransformer(self.embed_model_name, device="cpu")
        texts = [c.text for c in self.chunks]
        embeddings = self.embedder.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        embeddings = np.asarray(embeddings, dtype=np.float32)
        self.chunk_embeddings = embeddings

        dim = embeddings.shape[1]
        self.faiss_index = faiss.IndexFlatIP(dim)
        self.faiss_index.add(embeddings)

        tokenized_corpus = [_tokenize(t) for t in texts]
        self.bm25 = BM25Okapi(tokenized_corpus)

        return {
            "num_pages": self.num_pages,
            "num_chunks": len(self.chunks),
            "index_time_sec": round(time.perf_counter() - t0, 2),
        }

    def retrieve(
        self,
        query: str,
        mode: str = "hybrid_rrf",
        top_k: int = 4,
        rrf_k: int = 60,
    ) -> List[RetrievedChunk]:
        assert self.embedder is not None and self.faiss_index is not None and self.bm25 is not None

        q_vec = self.embedder.encode([query], normalize_embeddings=True, show_progress_bar=False)
        q_vec = np.asarray(q_vec, dtype=np.float32)

        fetch_k = min(len(self.chunks), max(top_k * 5, 20))
        dense_scores, dense_ids = self.faiss_index.search(q_vec, fetch_k)

        dense_map: Dict[int, float] = {}
        for sc, cid in zip(dense_scores[0], dense_ids[0]):
            if cid >= 0:
                dense_map[int(cid)] = float(sc)

        q_tokens = _tokenize(query)
        bm25_all = self.bm25.get_scores(q_tokens)

        if mode == "dense":
            out = []
            for sc, cid in zip(dense_scores[0][:top_k], dense_ids[0][:top_k]):
                if cid >= 0:
                    c_idx = int(cid)
                    out.append(
                        RetrievedChunk(
                            chunk=self.chunks[c_idx],
                            score=float(sc),
                            dense_sim=float(sc),
                            bm25_score=float(bm25_all[c_idx]),
                            method="dense",
                        )
                    )
            return out

        # Hybrid Reciprocal Rank Fusion (Dense FAISS + Sparse BM25)
        rrf_scores: Dict[int, float] = {}
        for rank, cid in enumerate(dense_ids[0], start=1):
            if cid >= 0:
                rrf_scores[int(cid)] = rrf_scores.get(int(cid), 0.0) + 1.0 / (rrf_k + rank)

        bm25_top_ids = np.argsort(bm25_all)[::-1][:fetch_k]
        for rank, cid in enumerate(bm25_top_ids, start=1):
            if bm25_all[cid] > 0:
                rrf_scores[int(cid)] = rrf_scores.get(int(cid), 0.0) + 1.0 / (rrf_k + rank)

        ranked = sorted(rrf_scores.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        out = []
        for cid, rrf_sc in ranked:
            # Exact cosine similarity even if chunk came purely from BM25
            d_sim = dense_map.get(cid)
            if d_sim is None and self.chunk_embeddings is not None:
                d_sim = float(np.dot(q_vec[0], self.chunk_embeddings[cid]))
            out.append(
                RetrievedChunk(
                    chunk=self.chunks[cid],
                    score=float(rrf_sc),
                    dense_sim=float(d_sim or 0.0),
                    bm25_score=float(bm25_all[cid]),
                    method="hybrid_rrf",
                )
            )
        return out

    def evaluate_confidence_gate(
        self,
        retrieved: List[RetrievedChunk],
        min_dense_sim: float = 0.34,
    ) -> Dict:
        """
        Pre-Generation Hallucination Firewall:
        Checks whether retrieved passages actually carry strong semantic evidence.
        """
        if not retrieved:
            return {"passed": False, "max_dense_sim": 0.0, "max_bm25": 0.0, "label": "NO_EVIDENCE"}
        max_dense = max(r.dense_sim for r in retrieved)
        max_bm25 = max(r.bm25_score for r in retrieved)
        passed = max_dense >= min_dense_sim
        if max_dense >= 0.52:
            label = "HIGH_CONFIDENCE"
        elif passed:
            label = "MODERATE_CONFIDENCE"
        else:
            label = "LOW_CONFIDENCE_BLOCK"
        return {
            "passed": passed,
            "max_dense_sim": round(max_dense, 3),
            "max_bm25": round(max_bm25, 2),
            "label": label,
        }

    def verify_grounding(self, answer: str, retrieved: List[RetrievedChunk]) -> Dict:
        """
        Post-Generation Claim Verifier:
        Scores each sentence of the SLM's output against retrieved PDF chunks using local embeddings.
        """
        ans_low = answer.lower()
        refusal_markers = [
            "not present in the provided document",
            "not mentioned in the provided",
            "does not contain",
            "not specified in the document",
        ]
        if any(m in ans_low for m in refusal_markers):
            return {
                "overall_score": 100.0,
                "verdict": "SAFE_REFUSAL",
                "claims": [
                    {
                        "sentence": answer.strip(),
                        "support_score": 1.0,
                        "best_page": None,
                        "status": "SAFE_REFUSAL",
                    }
                ],
            }

        sentences = _split_sentences(answer)
        if not sentences or not retrieved or self.embedder is None:
            return {"overall_score": 0.0, "verdict": "UNVERIFIED", "claims": []}

        sent_vecs = np.asarray(
            self.embedder.encode(sentences, normalize_embeddings=True, show_progress_bar=False),
            dtype=np.float32,
        )
        chunk_texts = [r.chunk.text for r in retrieved]
        chunk_vecs = np.asarray(
            self.embedder.encode(chunk_texts, normalize_embeddings=True, show_progress_bar=False),
            dtype=np.float32,
        )

        sim_matrix = np.matmul(sent_vecs, chunk_vecs.T)
        claims = []
        scores = []
        for i, sent in enumerate(sentences):
            best_j = int(np.argmax(sim_matrix[i]))
            best_sim = float(sim_matrix[i, best_j])
            best_page = retrieved[best_j].chunk.page_num
            # Also check lexical overlap boost for numbers/acronyms
            s_toks = set(_tokenize(sent))
            c_toks = set(_tokenize(chunk_texts[best_j]))
            num_toks = {t for t in s_toks if any(ch.isdigit() for ch in t)}
            num_match = (len(num_toks & c_toks) / len(num_toks)) if num_toks else 1.0
            blended = round(min(1.0, (0.8 * best_sim) + (0.2 * num_match)), 3)

            if blended >= 0.56:
                status = "VERIFIED"
            elif blended >= 0.40:
                status = "PARTIAL"
            else:
                status = "UNSUPPORTED"

            scores.append(blended)
            claims.append(
                {
                    "sentence": sent,
                    "support_score": blended,
                    "best_page": best_page,
                    "status": status,
                }
            )

        overall = round(float(np.mean(scores)) * 100.0, 1)
        verdict = "GROUNDED" if overall >= 62 else ("REVIEW_NEEDED" if overall >= 45 else "HALLUCINATION_RISK")
        return {"overall_score": overall, "verdict": verdict, "claims": claims}

    def build_prompt(self, query: str, retrieved: List[RetrievedChunk], copilot_mode: str = "qa") -> str:
        context_blocks = [
            f"[Excerpt {i} | Page {item.chunk.page_num}]\n{item.chunk.text}"
            for i, item in enumerate(retrieved, start=1)
        ]
        context_str = "\n\n".join(context_blocks)

        if copilot_mode == "quiz":
            return (
                "You are a Coding Pro AI-Campus Exam Generator running locally on-device. "
                "Using ONLY the document excerpts below, generate 3 high-quality Multiple Choice Questions (MCQs) "
                "relevant to the user's topic.\n"
                "Format each question with: Q#, Options A-D, Correct Answer, and exact [Page X] citation.\n"
                "Never invent syllabus topics not present in the excerpts.\n\n"
                f"DOCUMENT EXCERPTS:\n{context_str}\n\n"
                f"TOPIC REQUEST: {query}\n\n"
                "GENERATED GROUNDED QUIZ:"
            )

        if copilot_mode == "audit":
            return (
                "You are a University Dean's Curriculum Auditor running locally on Planto OS. "
                "Using ONLY the excerpts below, produce a structured executive audit covering:\n"
                "- Key Facts / Courses / Credits Found (with [Page X] citations)\n"
                "- Industry & AI-Readiness Observations strictly tied to the text\n"
                "- Missing / Unspecified Items (if the excerpts do not mention something asked)\n\n"
                f"DOCUMENT EXCERPTS:\n{context_str}\n\n"
                f"AUDIT REQUEST: {query}\n\n"
                "EXECUTIVE AUDIT:"
            )

        # Default: Strict Grounded Q&A
        return (
            "You are CampusOS EdgeAI, a strict on-device academic document assistant. "
            "Answer the user's question ONLY using the provided PDF excerpts below.\n"
            "Strict Rules:\n"
            "1. Cite the exact page number(s) in brackets like [Page 14] for every factual claim.\n"
            "2. If the excerpts do NOT explicitly contain the answer, reply EXACTLY with: "
            "'This information is not present in the provided document.' Do NOT guess, assume, or use outside knowledge.\n"
            "3. Keep your answer crisp, accurate, and easy for a Vice Chancellor or student to verify (2-5 sentences or bullets).\n\n"
            f"DOCUMENT EXCERPTS:\n{context_str}\n\n"
            f"QUESTION: {query}\n\n"
            "ANSWER:"
        )

    def answer_stream(
        self,
        query: str,
        model: str = "qwen2.5:1.5b",
        mode: str = "hybrid_rrf",
        top_k: int = 4,
        copilot_mode: str = "qa",
        use_firewall: bool = True,
        firewall_threshold: float = 0.34,
        base_url: str = LOCAL_OLLAMA_BASE,
    ) -> Generator[Dict, None, None]:
        """
        Streams tokens from local Ollama while tracking retrieval time, TTFT,
        tokens/sec, RAM, confidence gate, and post-generation claim verification.
        Yields:
          {"type": "meta", ...}
          {"type": "token", "text": "..."}
          {"type": "done", "result": {...}}
        """
        enforce_localhost(base_url)

        t0 = time.perf_counter()
        retrieved = self.retrieve(query=query, mode=mode, top_k=top_k)
        retrieval_sec = time.perf_counter() - t0

        gate = self.evaluate_confidence_gate(retrieved, min_dense_sim=firewall_threshold)
        passages_payload = [
            {
                "page": r.chunk.page_num,
                "score": round(r.score, 4),
                "dense_sim": round(r.dense_sim, 3),
                "bm25": round(r.bm25_score, 2),
                "text": r.chunk.text,
            }
            for r in retrieved
        ]
        cited_pages = sorted({r.chunk.page_num for r in retrieved})

        yield {
            "type": "meta",
            "retrieved_pages": cited_pages,
            "passages": passages_payload,
            "gate": gate,
            "retrieval_sec": round(retrieval_sec, 3),
        }

        # Instant Zero-Hallucination Firewall short-circuit for strict Q&A mode
        if use_firewall and copilot_mode == "qa" and not gate["passed"]:
            refusal_msg = (
                "This information is not present in the provided document. "
                f"(Blocked instantly by On-Device Hallucination Firewall — max semantic match {gate['max_dense_sim']} < {firewall_threshold} threshold.)"
            )
            yield {"type": "token", "text": refusal_msg}
            total_sec = round(time.perf_counter() - t0, 3)
            verification = self.verify_grounding(refusal_msg, retrieved)
            yield {
                "type": "done",
                "result": {
                    "query": query,
                    "answer": refusal_msg,
                    "retrieved_pages": cited_pages,
                    "passages": passages_payload,
                    "gate": gate,
                    "firewall_triggered": True,
                    "verification": verification,
                    "retrieval_sec": round(retrieval_sec, 3),
                    "ttft_sec": total_sec,
                    "generation_sec": 0.0,
                    "total_sec": total_sec,
                    "tokens_per_sec": 0.0,
                    "eval_tokens": 0,
                    "memory": get_system_telemetry(),
                    "model": model,
                    "mode": mode,
                },
            }
            return

        prompt = self.build_prompt(query, retrieved, copilot_mode=copilot_mode)
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": True,
            "options": {
                "temperature": 0.1 if copilot_mode == "qa" else 0.25,
                "num_predict": 320 if copilot_mode == "qa" else 512,
                "num_ctx": 3072,
            },
        }

        t_gen = time.perf_counter()
        first_token_sec = None
        chunks_out: List[str] = []
        eval_count = 0
        eval_duration_ns = 0

        with requests.post(f"{base_url}/api/generate", json=payload, stream=True, timeout=180) as resp:
            resp.raise_for_status()
            for raw_line in resp.iter_lines(decode_unicode=True):
                if not raw_line:
                    continue
                obj = json.loads(raw_line)
                tok = obj.get("response", "")
                if tok:
                    if first_token_sec is None:
                        first_token_sec = round(time.perf_counter() - t0, 3)
                    chunks_out.append(tok)
                    yield {"type": "token", "text": tok}
                if obj.get("done"):
                    eval_count = int(obj.get("eval_count", 0) or 0)
                    eval_duration_ns = int(obj.get("eval_duration", 0) or 0)
                    break

        gen_sec = time.perf_counter() - t_gen
        total_sec = time.perf_counter() - t0
        full_answer = "".join(chunks_out).strip()

        if eval_duration_ns > 0 and eval_count > 0:
            tps = round(eval_count / (eval_duration_ns / 1e9), 1)
        elif gen_sec > 0:
            tps = round(max(1, len(full_answer.split())) * 1.3 / gen_sec, 1)
        else:
            tps = 0.0

        verification = self.verify_grounding(full_answer, retrieved)

        yield {
            "type": "done",
            "result": {
                "query": query,
                "answer": full_answer,
                "retrieved_pages": cited_pages,
                "passages": passages_payload,
                "gate": gate,
                "firewall_triggered": False,
                "verification": verification,
                "retrieval_sec": round(retrieval_sec, 3),
                "ttft_sec": first_token_sec if first_token_sec is not None else round(total_sec, 3),
                "generation_sec": round(gen_sec, 3),
                "total_sec": round(total_sec, 3),
                "tokens_per_sec": tps,
                "eval_tokens": eval_count,
                "memory": get_system_telemetry(),
                "model": model,
                "mode": mode,
            },
        }

    def answer(
        self,
        query: str,
        model: str = "qwen2.5:1.5b",
        mode: str = "hybrid_rrf",
        top_k: int = 4,
        copilot_mode: str = "qa",
        use_firewall: bool = False,
        firewall_threshold: float = 0.34,
        base_url: str = LOCAL_OLLAMA_BASE,
    ) -> Dict:
        """Non-streaming convenience wrapper returning the final result dictionary."""
        final_res = None
        for ev in self.answer_stream(
            query=query,
            model=model,
            mode=mode,
            top_k=top_k,
            copilot_mode=copilot_mode,
            use_firewall=use_firewall,
            firewall_threshold=firewall_threshold,
            base_url=base_url,
        ):
            if ev["type"] == "done":
                final_res = ev["result"]
        assert final_res is not None
        return final_res
