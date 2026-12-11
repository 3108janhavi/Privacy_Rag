"""Federated Coordinator implementation for federated retrieval.

The FederatedCoordinator:
- Manages connections to registered ClientNode instances
- Encodes queries into normalized embeddings once
- Selectively routes queries via dynamic QueryAnalyzerAndRouter
- Broadcasts the query embedding to target clients
- Collects candidate sets and raw cosine similarity scores
- Supports pluggable defense layers (e.g. MIRABELDefense, ACDFedRAGDefense)
- Performs global ranking and returns the top globally relevant documents
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
import numpy as np
from sentence_transformers import SentenceTransformer

from .client import ClientNode


class FederatedCoordinator:
    """Coordinates federated search queries across distributed client nodes."""

    def __init__(
        self,
        clients: List[ClientNode],
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        model: Optional[SentenceTransformer] = None,
        defense: Optional[Any] = None,
        router: Optional[Any] = None,
    ) -> None:
        """Initialize the federated coordinator.

        Args:
            clients: List of ClientNode instances registered with the coordinator.
            model_name: HuggingFace model identifier for sentence embeddings.
            model: Optional pre-instantiated SentenceTransformer instance.
            defense: Optional pluggable defense instance (e.g., MIRABELDefense, ACDFedRAGDefense).
            router: Optional query-sensitive router (e.g., QueryAnalyzerAndRouter).
        """
        self.clients: List[ClientNode] = list(clients)
        self.model_name: str = model_name
        self.model: SentenceTransformer = (
            model if model is not None else SentenceTransformer(model_name)
        )
        self.defense: Optional[Any] = defense
        self.router: Optional[Any] = router

        self.last_defense_triggered: bool = False
        self.last_ranking_trace: List[Dict[str, Any]] = []
        self.last_query_analysis: Optional[Dict[str, Any]] = None
        self.last_selected_clients: List[ClientNode] = []
        self.last_defense_details: Dict[str, Any] = self._default_defense_details()

    @staticmethod
    def _default_defense_details(
        query: str = "",
        defense_name: str = "None",
        strategy: str = "none",
        defense_active: bool = False,
        error: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Creates a clean, non-stale default dictionary for coordinator.last_defense_details."""
        return {
            "query": query,
            "defense_active": defense_active,
            "defense_applied": False,
            "defense_triggered": False,
            "defense_name": defense_name,
            "strategy": strategy,
            "triggered_doc_ids": [],
            "triggered_doc_id": None,
            "original_score": None,
            "adaptive_penalty": 0.0,
            "additional_margin": 0.0,
            "penalty": 0.0,
            "adjusted_score": None,
            "original_rank": None,
            "final_rank": None,
            "moved_down": False,
            "displacement_possible": False,
            "local_gap": None,
            "local_signal_normalized": None,
            "local_triggered": False,
            "cross_client_std": None,
            "cross_signal_normalized": None,
            "cross_triggered": False,
            "signals": {},
            "per_doc": {},
            "ranking_trace": [],
            "error": error,
        }

    @staticmethod
    def _flatten_candidates(client_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Flattens per-client or flattened candidate structures into uniform candidate dicts."""
        if not client_results:
            return []
        if "score" in client_results[0] and "documents" not in client_results[0]:
            return [dict(c) for c in client_results]

        flattened: List[Dict[str, Any]] = []
        for client_res in client_results:
            client_id = client_res.get("client_id", 0)
            domain = client_res.get("domain", "")
            docs = client_res.get("documents", [])
            scores = client_res.get("scores", [])

            for doc, score in zip(docs, scores):
                flattened.append({
                    "doc_id": doc["doc_id"],
                    "text": doc["text"],
                    "score": float(score),
                    "client_id": client_id,
                    "domain": domain,
                })
        return flattened

    def search(
        self,
        query: str,
        top_k_per_client: int = 5,
        global_top_k: int = 5,
        defense: Optional[Any] = None,
        router: Optional[Any] = None,
    ) -> List[Dict[str, Any]]:
        """Converts query to embedding once, selectively broadcasts to clients, and merges top results.

        If a router is active, selectively queries only relevant client partitions.
        If a defense layer is active, raw candidate sets pass through
        defense.inspect_and_defend() prior to global merging and ranking.

        Args:
            query: User search text query.
            top_k_per_client: Number of candidate documents to request from each client.
            global_top_k: Number of highest-scoring documents to return after global merging.
            defense: Optional per-call defense instance overriding coordinator default defense.
            router: Optional per-call router instance overriding coordinator default router.

        Returns:
            List[Dict]: Merged top documents formatted as:
                [
                    {
                        "doc_id": str,
                        "text": str,
                        "score": float,
                        "client_id": int,
                        "domain": str
                    },
                    ...
                ]
        """
        active_defense = defense if defense is not None else self.defense
        defense_name = type(active_defense).__name__ if active_defense is not None else "Undefended"
        default_strategy = getattr(
            active_defense,
            "baseline_strategy",
            "mirabel_purge" if defense_name == "MIRABELDefense" else "none",
        )

        # Always reset per-query tracking attributes so previous queries never leak state
        self.last_defense_triggered = False
        self.last_ranking_trace = []
        self.last_query_analysis = None
        self.last_selected_clients = []
        self.last_defense_details = self._default_defense_details(
            query=query,
            defense_name=defense_name,
            strategy=default_strategy,
            defense_active=active_defense is not None,
        )

        if not self.clients:
            return []

        try:
            # Convert query to normalized embedding once
            raw_embedding = self.model.encode(
                [query],
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            query_embedding = np.ascontiguousarray(raw_embedding, dtype=np.float32)

            # 1. Dynamic Client Routing
            active_router = router if router is not None else self.router
            if (
                active_router is not None
                and hasattr(active_router, "analyze_query")
                and hasattr(active_router, "select_clients")
            ):
                self.last_query_analysis = active_router.analyze_query(query)
                target_clients = active_router.select_clients(self.last_query_analysis, self.clients)
                self.last_selected_clients = target_clients
            else:
                self.last_query_analysis = None
                target_clients = self.clients
                self.last_selected_clients = list(self.clients)

            # 2. Broadcast query embedding ONLY to selected target clients
            raw_client_results: List[Dict[str, Any]] = []
            for client in target_clients:
                client_res = client.search(query_embedding, top_k=top_k_per_client)
                raw_client_results.append(client_res)

            # Snapshot pre-defense global baseline scores & ranks before applying defense
            raw_pool = self._flatten_candidates(raw_client_results)
            raw_pool.sort(key=lambda item: item["score"], reverse=True)
            original_rank_map: Dict[str, int] = {}
            original_score_map: Dict[str, float] = {}
            for orig_idx, item in enumerate(raw_pool, start=1):
                did = item["doc_id"]
                if did not in original_rank_map:
                    original_rank_map[did] = orig_idx
                    original_score_map[did] = float(item["score"])

            # 3. Pluggable Defense Layer
            raw_audit: Dict[str, Any] = {}
            if active_defense is not None and hasattr(active_defense, "inspect_and_defend"):
                defense_output = active_defense.inspect_and_defend(raw_client_results)
                if isinstance(defense_output, tuple) and len(defense_output) == 2:
                    client_results, triggered = defense_output
                    self.last_defense_triggered = bool(triggered)
                else:
                    client_results = defense_output
                    self.last_defense_triggered = bool(getattr(active_defense, "last_triggered", False))
                candidate_audit = getattr(active_defense, "last_audit_details", None)
                if isinstance(candidate_audit, dict):
                    raw_audit = dict(candidate_audit)
            else:
                client_results = raw_client_results
                self.last_defense_triggered = False

            # 4. Global candidate collection & re-ranking using updated scores
            all_candidates = self._flatten_candidates(client_results)
            per_doc_audit: Dict[str, Dict[str, Any]] = {
                k: dict(v) for k, v in (raw_audit.get("per_doc", {}) or {}).items()
            }
            strategy_name = raw_audit.get("strategy", default_strategy)

            if strategy_name == "adaptive_penalty":
                all_candidates.sort(
                    key=lambda item: (
                        float(item["score"]),
                        0 if per_doc_audit.get(item["doc_id"], {}).get("triggered", False) else 1,
                    ),
                    reverse=True,
                )
            else:
                all_candidates.sort(key=lambda item: item["score"], reverse=True)

            final_rank_map: Dict[str, int] = {}
            for final_idx, item in enumerate(all_candidates, start=1):
                did = item["doc_id"]
                if did not in final_rank_map:
                    final_rank_map[did] = final_idx

            # Merge rank transitions back into per_doc_audit
            for did, orig_r in original_rank_map.items():
                entry = per_doc_audit.setdefault(did, {
                    "doc_id": did,
                    "original_score": original_score_map.get(did, 0.0),
                    "triggered": False,
                    "adaptive_penalty": 0.0,
                    "additional_margin": 0.0,
                    "penalty": 0.0,
                    "adjusted_score": original_score_map.get(did, 0.0),
                    "displacement_possible": False,
                })
                entry["original_rank"] = orig_r
                entry["final_rank"] = final_rank_map.get(did)

            # Build full ranking trace comparing original vs post-defense rank & score
            ranking_trace: List[Dict[str, Any]] = []
            for final_rank, cand in enumerate(all_candidates[:global_top_k], start=1):
                did = cand["doc_id"]
                orig_rank = original_rank_map.get(did)
                orig_score = original_score_map.get(did, float(cand["score"]))
                adj_score = float(cand["score"])
                doc_audit = per_doc_audit.get(did, {})
                penalty = float(doc_audit.get("penalty", max(0.0, orig_score - adj_score)))
                adaptive_penalty = float(doc_audit.get("adaptive_penalty", penalty))
                additional_margin = float(doc_audit.get("additional_margin", 0.0))
                penalized_base = float(doc_audit.get("penalized_score_base", adj_score))
                triggered_doc = bool(doc_audit.get("triggered", False))
                disp_possible = bool(doc_audit.get("displacement_possible", False))
                moved_down = (orig_rank is not None) and (final_rank > orig_rank)

                ranking_trace.append({
                    "doc_id": did,
                    "client_id": cand.get("client_id", 0),
                    "domain": cand.get("domain", ""),
                    "text": cand.get("text", ""),
                    "original_rank": orig_rank,
                    "final_rank": final_rank,
                    "rank_change": (final_rank - orig_rank) if orig_rank is not None else 0,
                    "moved_down": moved_down,
                    "original_score": orig_score,
                    "adaptive_penalty": adaptive_penalty,
                    "additional_margin": additional_margin,
                    "penalized_score_base": penalized_base,
                    "adjusted_score": adj_score,
                    "penalty": penalty,
                    "triggered": triggered_doc,
                    "displacement_possible": disp_possible,
                    "local_gap": doc_audit.get("local_gap"),
                    "local_signal_normalized": doc_audit.get("local_signal_normalized"),
                    "cross_dispersion": doc_audit.get("cross_dispersion"),
                    "cross_signal_normalized": doc_audit.get("cross_signal_normalized"),
                })
            self.last_ranking_trace = ranking_trace

            # Build unified, complete last_defense_details dictionary for current query
            triggered_ids = list(raw_audit.get("triggered_doc_ids") or [])
            primary_did: Optional[str] = None
            if triggered_ids:
                primary_did = triggered_ids[0]
            elif raw_pool:
                primary_did = raw_pool[0]["doc_id"]

            primary_audit = per_doc_audit.get(primary_did, {}) if primary_did else {}
            primary_orig_rank = original_rank_map.get(primary_did) if primary_did else None
            primary_final_rank = final_rank_map.get(primary_did) if primary_did else None
            primary_orig_score = (
                float(primary_audit.get("original_score", original_score_map.get(primary_did, 0.0)))
                if primary_did
                else None
            )
            primary_adj_score = (
                float(primary_audit.get("adjusted_score", primary_orig_score or 0.0))
                if primary_did
                else None
            )
            primary_adaptive_pen = float(primary_audit.get("adaptive_penalty", 0.0))
            primary_add_margin = float(primary_audit.get("additional_margin", 0.0))
            primary_total_pen = float(primary_audit.get("penalty", 0.0))
            primary_moved_down = (
                bool(self.last_defense_triggered)
                and (primary_orig_rank is not None)
                and ((primary_final_rank is None) or (primary_final_rank > primary_orig_rank))
            )

            signals_summary = {
                "use_local": raw_audit.get("use_local", getattr(active_defense, "use_local", None)),
                "use_cross": raw_audit.get("use_cross", getattr(active_defense, "use_cross", None)),
                "threshold": raw_audit.get("threshold", getattr(active_defense, "threshold", None)),
                "abs_score_threshold": getattr(active_defense, "abs_score_threshold", None),
                "local_gap_threshold": getattr(active_defense, "local_gap_threshold", None),
                "cross_client_std_threshold": getattr(active_defense, "cross_client_std_threshold", None),
                "local_gap": primary_audit.get("local_gap"),
                "local_signal_normalized": primary_audit.get("local_signal_normalized"),
                "local_triggered": bool(primary_audit.get("local_triggered", False)),
                "cross_client_std": raw_audit.get("cross_client_std", primary_audit.get("cross_dispersion")),
                "cross_signal_normalized": raw_audit.get(
                    "cross_signal_normalized",
                    primary_audit.get("cross_signal_normalized"),
                ),
                "cross_triggered": bool(raw_audit.get("cross_triggered", primary_audit.get("cross_triggered", False))),
            }

            merged_details = self._default_defense_details(
                query=query,
                defense_name=defense_name,
                strategy=strategy_name,
                defense_active=active_defense is not None,
            )
            merged_details.update(raw_audit)
            merged_details.update({
                "query": query,
                "defense_active": active_defense is not None,
                "defense_applied": bool(self.last_defense_triggered),
                "defense_triggered": bool(self.last_defense_triggered),
                "defense_name": defense_name,
                "strategy": strategy_name,
                "triggered_doc_ids": triggered_ids,
                "triggered_doc_id": triggered_ids[0] if triggered_ids else None,
                "original_score": primary_orig_score,
                "adaptive_penalty": primary_adaptive_pen,
                "additional_margin": primary_add_margin,
                "penalty": primary_total_pen,
                "adjusted_score": primary_adj_score,
                "original_rank": primary_orig_rank,
                "final_rank": primary_final_rank,
                "moved_down": primary_moved_down,
                "displacement_possible": bool(
                    primary_audit.get("displacement_possible", raw_audit.get("displacement_possible", False))
                ),
                "local_gap": signals_summary["local_gap"],
                "local_signal_normalized": signals_summary["local_signal_normalized"],
                "local_triggered": signals_summary["local_triggered"],
                "cross_client_std": signals_summary["cross_client_std"],
                "cross_signal_normalized": signals_summary["cross_signal_normalized"],
                "cross_triggered": signals_summary["cross_triggered"],
                "signals": signals_summary,
                "per_doc": per_doc_audit,
                "ranking_trace": ranking_trace,
                "error": None,
            })
            self.last_defense_details = merged_details

            # Return the merged top global_top_k documents
            return all_candidates[:global_top_k]

        except Exception as exc:
            self.last_defense_triggered = False
            self.last_ranking_trace = []
            err_details = self._default_defense_details(
                query=query,
                defense_name=defense_name,
                strategy=default_strategy,
                defense_active=active_defense is not None,
                error=str(exc),
            )
            self.last_defense_details = err_details
            raise
