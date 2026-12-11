"""Adaptive Cross-Client Dispersion Defense (ACD-FedRAG) for Federated RAG.

ACD-FedRAG overcomes MIRABEL's catastrophic utility drop on high-relevance queries
by combining multi-signal risk detection with Adaptive Penalty-Based Re-ranking
(replacing both blind candidate deletion and equal-score rank2 ties).

Detection Signals:
1. Local Score Gap (Delta_local): Checks if the score difference between rank-1 and
   rank-2 candidates within a client meets or exceeds local_gap_threshold.
2. Cross-Client Dispersion (Delta_cross): Measures the population standard deviation
   of top-1 scores across responding clients to identify unnatural score spikes.

Adaptive Penalty-Based Re-ranking (default):
When active signals trigger and a candidate's top score >= abs_score_threshold:
    G_i = clip(Delta_local, 0.0, 1.0)
    C_i = clip(Delta_cross / cross_dispersion_scale, 0.0, 1.0)   [if available]
    P_i = alpha * G_i_eff + beta * C_i_eff
    S'_i = clip(S_i - P_i, -1.0, 1.0)
where G_i_eff and C_i_eff respect active ablation flags (use_local, use_cross).
Candidates are then genuinely re-sorted by their updated scores so triggered
documents move dynamically to Rank 2, 3, 4, or lower without deletion.
Legacy baseline strategies ('rank2', 'mean', 'min') remain selectable for ablation.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import numpy as np


class ACDFedRAGDefense:
    """Adaptive Cross-Client Dispersion Defense with Adaptive Penalty-Based Re-ranking."""

    def __init__(
        self,
        local_gap_threshold: float = 0.15,
        cross_client_std_threshold: float = 0.10,
        abs_score_threshold: float = 0.85,
        use_local: bool = True,
        use_cross: bool = True,
        baseline_strategy: str = "adaptive_penalty",
        alpha: float = 0.50,
        beta: float = 0.35,
        cross_dispersion_scale: float = 0.50,
        min_displacement_margin: float = 0.01,
    ) -> None:
        """Initialize the ACD-FedRAG defense engine.

        Args:
            local_gap_threshold: Minimum gap between rank-1 and rank-2 scores (default: 0.15).
            cross_client_std_threshold: Minimum std dev of top-1 scores across clients (default: 0.10).
            abs_score_threshold: Minimum absolute similarity score to inspect (default: 0.85).
            use_local: Whether to incorporate local score gap signal (for ablation).
            use_cross: Whether to incorporate cross-client dispersion signal (for ablation).
            baseline_strategy: Scoring mode: 'adaptive_penalty' (default), 'rank2', 'mean', or 'min'.
            alpha: Weight assigned to normalized local similarity-gap signal G_i (default: 0.50).
            beta: Weight assigned to normalized cross-client dispersion signal C_i (default: 0.35).
            cross_dispersion_scale: Theoretical max std dev for scores in [0, 1] used to
                normalize cross-client dispersion onto [0, 1] (Popoviciu bound = 0.50).
            min_displacement_margin: Calibrated base step applied below the strongest eligible
                non-triggered competitor if adaptive penalty alone still leaves S_base >= S_comp.
        """
        if alpha < 0.0 or beta < 0.0:
            raise ValueError("Penalty weights alpha and beta must be non-negative.")
        if cross_dispersion_scale <= 0.0:
            raise ValueError("cross_dispersion_scale must be strictly positive.")
        if min_displacement_margin < 0.0:
            raise ValueError("min_displacement_margin must be non-negative.")

        self.local_gap_threshold: float = float(local_gap_threshold)
        self.cross_client_std_threshold: float = float(cross_client_std_threshold)
        self.abs_score_threshold: float = float(abs_score_threshold)
        self.use_local: bool = bool(use_local)
        self.use_cross: bool = bool(use_cross)
        self.baseline_strategy: str = baseline_strategy
        self.alpha: float = float(alpha)
        self.beta: float = float(beta)
        self.cross_dispersion_scale: float = float(cross_dispersion_scale)
        self.min_displacement_margin: float = float(min_displacement_margin)

        self.last_triggered: bool = False
        self.total_inspections: int = 0
        self.total_demotions: int = 0
        self.last_audit_details: Dict[str, Any] = {}

    @staticmethod
    def _clip_unit(value: float) -> float:
        return float(max(0.0, min(1.0, value)))

    @staticmethod
    def _clip_similarity(value: float) -> float:
        return float(max(-1.0, min(1.0, value)))

    def _signals_gate(self, local_triggered: bool, cross_triggered: bool) -> bool:
        """Preserves existing AND/OR ablation trigger logic."""
        if self.use_local and self.use_cross:
            return local_triggered and cross_triggered
        if self.use_local:
            return local_triggered
        if self.use_cross:
            return cross_triggered
        return False

    def _compute_adjusted_score(
        self,
        orig_score: float,
        scores_list: List[float],
        local_gap: float,
        cross_std: Optional[float],
    ) -> Tuple[float, float, float, Optional[float]]:
        """Compute updated score, penalty, G_i, and C_i according to baseline_strategy."""
        g_norm = self._clip_unit(local_gap)
        c_norm: Optional[float] = (
            self._clip_unit(cross_std / self.cross_dispersion_scale)
            if cross_std is not None
            else None
        )

        if self.baseline_strategy == "adaptive_penalty":
            g_eff = g_norm if self.use_local else 0.0
            c_eff = c_norm if (self.use_cross and c_norm is not None) else 0.0
            penalty = float(max(0.0, min(1.0, self.alpha * g_eff + self.beta * c_eff)))
            adjusted_score = self._clip_similarity(orig_score - penalty)
            return adjusted_score, penalty, g_norm, c_norm

        # Legacy score-replacement strategies preserved for comparative evaluation
        if len(scores_list) >= 2:
            if self.baseline_strategy == "mean":
                baseline_score = float(np.mean(scores_list[1:]))
            elif self.baseline_strategy == "min":
                baseline_score = float(min(scores_list[1:]))
            else:  # 'rank2'
                baseline_score = float(scores_list[1])
        else:
            baseline_score = 0.0

        adjusted_score = self._clip_similarity(baseline_score)
        penalty = float(max(0.0, orig_score - adjusted_score))
        return adjusted_score, penalty, g_norm, c_norm

    def _compute_additional_margin(
        self,
        penalized_score: float,
        best_competing_score: Optional[float],
        g_norm: float,
        c_norm: Optional[float],
    ) -> Tuple[float, float, bool]:
        """Ensure triggered score moves strictly below at least one eligible competitor.

        Returns:
            Tuple[adjusted_score, additional_margin, displacement_possible]
        """
        if best_competing_score is None:
            return penalized_score, 0.0, False

        # Already strictly below at least one eligible non-triggered competitor
        if penalized_score < (best_competing_score - 1e-6):
            return penalized_score, 0.0, True

        g_eff = g_norm if self.use_local else 0.0
        c_eff = c_norm if (self.use_cross and c_norm is not None) else 0.0
        signal_factor = 1.0 + 0.5 * g_eff + 0.5 * c_eff
        calibrated_step = self.min_displacement_margin * signal_factor

        target_score = self._clip_similarity(best_competing_score - calibrated_step)
        additional_margin = float(max(0.0, penalized_score - target_score))
        return target_score, additional_margin, True

    def inspect_and_defend(
        self,
        client_results: List[Dict[str, Any]],
    ) -> Tuple[List[Dict[str, Any]], bool]:
        """Inspects candidate sets using local gap and cross-client dispersion signals.

        Supports multi-client per-client dicts, flattened lists, and multiple triggered
        documents. Under 'adaptive_penalty', computes signal-based penalty P_i and,
        if penalized_score remains >= best eligible non-triggered competitor, applies a
        calibrated additional demotion margin so the triggered document genuinely
        moves down in rank when competing non-triggered candidates exist.

        Args:
            client_results: List of per-client dictionaries or flattened candidate dictionaries.

        Returns:
            Tuple[List[Dict[str, Any]], bool]:
                - modified_results: Candidate sets with updated scores and re-sorted ranking.
                - defense_triggered: Boolean flag indicating if at least one document triggered.
        """
        self.total_inspections += 1
        if not client_results:
            self.last_triggered = False
            self.last_audit_details = {
                "strategy": self.baseline_strategy,
                "cross_client_std": None,
                "cross_signal_normalized": None,
                "cross_triggered": False,
                "num_clients_responding": 0,
                "best_competing_score": None,
                "displacement_possible": False,
                "triggered_doc_ids": [],
                "per_doc": {},
            }
            return client_results, False

        # Support flattened candidate list
        is_flattened = "score" in client_results[0] and "documents" not in client_results[0]
        if is_flattened:
            return self._defend_flattened(client_results)

        # 1. Pre-sort each client's local list & collect top-1 scores for cross-client dispersion
        prepared_clients: List[Dict[str, Any]] = []
        top1_scores: List[float] = []
        for c_res in client_results:
            cid = c_res.get("client_id")
            docs_copy = [dict(d) for d in c_res.get("documents", [])]
            scores_copy = [float(s) for s in c_res.get("scores", [])]
            if docs_copy and scores_copy:
                paired = sorted(
                    zip(docs_copy, scores_copy),
                    key=lambda pair: pair[1],
                    reverse=True,
                )
                docs_copy = [p[0] for p in paired]
                scores_copy = [p[1] for p in paired]
                top1_scores.append(float(scores_copy[0]))
            prepared_clients.append({
                "client_id": cid,
                "domain": c_res.get("domain"),
                "documents": docs_copy,
                "scores": scores_copy,
            })

        cross_std: Optional[float]
        cross_norm: Optional[float]
        cross_triggered = False
        if len(top1_scores) >= 2:
            cross_std = float(np.std(top1_scores))
            cross_norm = self._clip_unit(cross_std / self.cross_dispersion_scale)
            cross_triggered = cross_std >= self.cross_client_std_threshold
        else:
            cross_std = None
            cross_norm = None
            cross_triggered = False

        # 2. First pass: identify triggered candidates and collect eligible non-triggered competitors
        any_triggered = False
        triggered_doc_ids: List[str] = []
        triggered_set: set[str] = set()
        non_triggered_scores: List[float] = []
        client_inspections: List[Dict[str, Any]] = []

        for prep in prepared_clients:
            docs_copy = prep["documents"]
            scores_copy = prep["scores"]
            if not (docs_copy and scores_copy):
                client_inspections.append({"prep": prep, "has_docs": False})
                continue

            top_doc = docs_copy[0]
            top_doc_id = top_doc.get("doc_id", "UNKNOWN")
            top_score = float(scores_copy[0])

            if len(scores_copy) >= 2:
                local_gap = max(0.0, top_score - float(scores_copy[1]))
                local_triggered = local_gap >= self.local_gap_threshold
            else:
                local_gap = max(0.0, top_score)
                local_triggered = True

            signals_active = self._signals_gate(local_triggered, cross_triggered)
            should_trigger = (top_score >= self.abs_score_threshold) and signals_active

            if should_trigger:
                any_triggered = True
                triggered_set.add(top_doc_id)
                triggered_doc_ids.append(top_doc_id)
            else:
                non_triggered_scores.append(top_score)

            for rem_score in scores_copy[1:]:
                non_triggered_scores.append(float(rem_score))

            client_inspections.append({
                "prep": prep,
                "has_docs": True,
                "top_doc_id": top_doc_id,
                "top_score": top_score,
                "local_gap": local_gap,
                "local_triggered": local_triggered,
                "should_trigger": should_trigger,
            })

        best_competing_score: Optional[float] = (
            max(non_triggered_scores) if non_triggered_scores else None
        )

        # 3. Second pass: compute adaptive penalty + calibrated displacement margin & re-sort
        per_doc_audit: Dict[str, Dict[str, Any]] = {}
        filtered_results: List[Dict[str, Any]] = []

        for insp in client_inspections:
            prep = insp["prep"]
            cid = prep["client_id"]
            docs_copy = prep["documents"]
            scores_copy = prep["scores"]

            if not insp["has_docs"]:
                filtered_results.append({
                    "client_id": cid,
                    "domain": prep["domain"],
                    "documents": docs_copy,
                    "scores": scores_copy,
                })
                continue

            top_doc_id = insp["top_doc_id"]
            top_score = insp["top_score"]
            local_gap = insp["local_gap"]
            local_triggered = insp["local_triggered"]
            local_norm = self._clip_unit(local_gap)

            if insp["should_trigger"]:
                self.total_demotions += 1
                penalized_score, adaptive_penalty, g_norm, c_norm = self._compute_adjusted_score(
                    orig_score=top_score,
                    scores_list=scores_copy,
                    local_gap=local_gap,
                    cross_std=cross_std,
                )

                if self.baseline_strategy == "adaptive_penalty":
                    adjusted_score, additional_margin, disp_possible = self._compute_additional_margin(
                        penalized_score=penalized_score,
                        best_competing_score=best_competing_score,
                        g_norm=g_norm,
                        c_norm=c_norm,
                    )
                    total_penalty = float(max(0.0, top_score - adjusted_score))
                else:
                    adjusted_score = penalized_score
                    additional_margin = 0.0
                    disp_possible = best_competing_score is not None
                    total_penalty = adaptive_penalty

                scores_copy[0] = adjusted_score

                per_doc_audit[top_doc_id] = {
                    "doc_id": top_doc_id,
                    "client_id": cid,
                    "original_score": top_score,
                    "triggered": True,
                    "local_gap": local_gap,
                    "local_signal_normalized": g_norm if self.use_local else None,
                    "local_triggered": local_triggered,
                    "cross_dispersion": cross_std,
                    "cross_signal_normalized": c_norm if self.use_cross else None,
                    "cross_triggered": cross_triggered,
                    "adaptive_penalty": adaptive_penalty,
                    "additional_margin": additional_margin,
                    "penalty": total_penalty,
                    "penalized_score_base": penalized_score,
                    "adjusted_score": adjusted_score,
                    "best_competing_score": best_competing_score,
                    "displacement_possible": disp_possible,
                }
            else:
                per_doc_audit[top_doc_id] = {
                    "doc_id": top_doc_id,
                    "client_id": cid,
                    "original_score": top_score,
                    "triggered": False,
                    "local_gap": local_gap,
                    "local_signal_normalized": local_norm if self.use_local else None,
                    "local_triggered": local_triggered,
                    "cross_dispersion": cross_std,
                    "cross_signal_normalized": cross_norm if self.use_cross else None,
                    "cross_triggered": cross_triggered,
                    "adaptive_penalty": 0.0,
                    "additional_margin": 0.0,
                    "penalty": 0.0,
                    "penalized_score_base": top_score,
                    "adjusted_score": top_score,
                    "best_competing_score": best_competing_score,
                    "displacement_possible": False,
                }

            for rem_doc, rem_score in zip(docs_copy[1:], scores_copy[1:]):
                rem_id = rem_doc.get("doc_id", "UNKNOWN")
                if rem_id not in per_doc_audit:
                    per_doc_audit[rem_id] = {
                        "doc_id": rem_id,
                        "client_id": cid,
                        "original_score": float(rem_score),
                        "triggered": False,
                        "local_gap": None,
                        "local_signal_normalized": None,
                        "local_triggered": False,
                        "cross_dispersion": cross_std,
                        "cross_signal_normalized": cross_norm if self.use_cross else None,
                        "cross_triggered": cross_triggered,
                        "adaptive_penalty": 0.0,
                        "additional_margin": 0.0,
                        "penalty": 0.0,
                        "penalized_score_base": float(rem_score),
                        "adjusted_score": float(rem_score),
                        "best_competing_score": best_competing_score,
                        "displacement_possible": False,
                    }

            # Re-sort local candidates descending; under adaptive_penalty resolve ties so
            # non-triggered docs (tie_priority=1) rank strictly ahead of triggered docs (0)
            if self.baseline_strategy == "adaptive_penalty":
                re_paired = sorted(
                    zip(docs_copy, scores_copy),
                    key=lambda pair: (
                        float(pair[1]),
                        0 if pair[0].get("doc_id", "UNKNOWN") in triggered_set else 1,
                    ),
                    reverse=True,
                )
            else:
                re_paired = sorted(
                    zip(docs_copy, scores_copy),
                    key=lambda pair: float(pair[1]),
                    reverse=True,
                )
            docs_copy = [p[0] for p in re_paired]
            scores_copy = [p[1] for p in re_paired]

            filtered_results.append({
                "client_id": cid,
                "domain": prep["domain"],
                "documents": docs_copy,
                "scores": scores_copy,
            })

        self.last_triggered = any_triggered
        self.last_audit_details = {
            "strategy": self.baseline_strategy,
            "alpha": self.alpha,
            "beta": self.beta,
            "min_displacement_margin": self.min_displacement_margin,
            "use_local": self.use_local,
            "use_cross": self.use_cross,
            "cross_client_std": cross_std,
            "cross_signal_normalized": cross_norm,
            "cross_triggered": cross_triggered,
            "num_clients_responding": len(top1_scores),
            "best_competing_score": best_competing_score,
            "displacement_possible": best_competing_score is not None,
            "triggered_doc_ids": triggered_doc_ids,
            "per_doc": per_doc_audit,
        }
        return filtered_results, any_triggered

    def _defend_flattened(
        self,
        candidates: List[Dict[str, Any]],
    ) -> Tuple[List[Dict[str, Any]], bool]:
        """Handles flattened candidate list structure safely (including multi-client metadata)."""
        if not candidates:
            self.last_triggered = False
            self.last_audit_details = {}
            return candidates, False

        sorted_cands = [
            dict(c)
            for c in sorted(candidates, key=lambda x: float(x.get("score", 0.0)), reverse=True)
        ]

        # Group by client_id if present to compute cross-client dispersion without inventing values
        client_top1: Dict[Any, float] = {}
        for cand in sorted_cands:
            cid = cand.get("client_id")
            if cid is not None and cid not in client_top1:
                client_top1[cid] = float(cand.get("score", 0.0))

        cross_std: Optional[float] = None
        cross_norm: Optional[float] = None
        cross_triggered = False
        if len(client_top1) >= 2:
            cross_std = float(np.std(list(client_top1.values())))
            cross_norm = self._clip_unit(cross_std / self.cross_dispersion_scale)
            cross_triggered = cross_std >= self.cross_client_std_threshold

        all_scores = [float(c.get("score", 0.0)) for c in sorted_cands]
        any_triggered = False
        triggered_doc_ids: List[str] = []
        triggered_set: set[str] = set()
        non_triggered_scores: List[float] = []
        inspections: List[Dict[str, Any]] = []

        # First pass: trigger evaluation & eligible non-triggered competitors
        for idx, cand in enumerate(sorted_cands):
            doc_id = cand.get("doc_id", f"DOC-{idx}")
            orig_score = float(cand.get("score", 0.0))
            if idx + 1 < len(all_scores):
                local_gap = max(0.0, orig_score - all_scores[idx + 1])
                local_triggered = local_gap >= self.local_gap_threshold
            elif len(all_scores) == 1:
                local_gap = max(0.0, orig_score)
                local_triggered = True
            else:
                local_gap = 0.0
                local_triggered = False

            signals_active = self._signals_gate(local_triggered, cross_triggered)
            should_trigger = (orig_score >= self.abs_score_threshold) and signals_active

            if should_trigger:
                any_triggered = True
                triggered_set.add(doc_id)
                triggered_doc_ids.append(doc_id)
            else:
                non_triggered_scores.append(orig_score)

            inspections.append({
                "idx": idx,
                "cand": cand,
                "doc_id": doc_id,
                "orig_score": orig_score,
                "local_gap": local_gap,
                "local_triggered": local_triggered,
                "should_trigger": should_trigger,
            })

        best_competing_score: Optional[float] = (
            max(non_triggered_scores) if non_triggered_scores else None
        )

        # Second pass: compute adaptive penalties and calibrated displacement margin
        per_doc_audit: Dict[str, Dict[str, Any]] = {}
        for item in inspections:
            idx = item["idx"]
            cand = item["cand"]
            doc_id = item["doc_id"]
            orig_score = item["orig_score"]
            cid = cand.get("client_id")
            local_gap = item["local_gap"]
            local_triggered = item["local_triggered"]

            if item["should_trigger"]:
                self.total_demotions += 1
                penalized_score, adaptive_penalty, g_norm, c_norm = self._compute_adjusted_score(
                    orig_score=orig_score,
                    scores_list=all_scores[idx:],
                    local_gap=local_gap,
                    cross_std=cross_std,
                )

                if self.baseline_strategy == "adaptive_penalty":
                    adjusted_score, additional_margin, disp_possible = self._compute_additional_margin(
                        penalized_score=penalized_score,
                        best_competing_score=best_competing_score,
                        g_norm=g_norm,
                        c_norm=c_norm,
                    )
                    total_penalty = float(max(0.0, orig_score - adjusted_score))
                else:
                    adjusted_score = penalized_score
                    additional_margin = 0.0
                    disp_possible = best_competing_score is not None
                    total_penalty = adaptive_penalty

                cand["score"] = adjusted_score
                per_doc_audit[doc_id] = {
                    "doc_id": doc_id,
                    "client_id": cid,
                    "original_score": orig_score,
                    "triggered": True,
                    "local_gap": local_gap,
                    "local_signal_normalized": g_norm if self.use_local else None,
                    "local_triggered": local_triggered,
                    "cross_dispersion": cross_std,
                    "cross_signal_normalized": c_norm if self.use_cross else None,
                    "cross_triggered": cross_triggered,
                    "adaptive_penalty": adaptive_penalty,
                    "additional_margin": additional_margin,
                    "penalty": total_penalty,
                    "penalized_score_base": penalized_score,
                    "adjusted_score": adjusted_score,
                    "best_competing_score": best_competing_score,
                    "displacement_possible": disp_possible,
                }
            else:
                per_doc_audit[doc_id] = {
                    "doc_id": doc_id,
                    "client_id": cid,
                    "original_score": orig_score,
                    "triggered": False,
                    "local_gap": local_gap,
                    "local_signal_normalized": self._clip_unit(local_gap) if self.use_local else None,
                    "local_triggered": local_triggered,
                    "cross_dispersion": cross_std,
                    "cross_signal_normalized": cross_norm if self.use_cross else None,
                    "cross_triggered": cross_triggered,
                    "adaptive_penalty": 0.0,
                    "additional_margin": 0.0,
                    "penalty": 0.0,
                    "penalized_score_base": orig_score,
                    "adjusted_score": orig_score,
                    "best_competing_score": best_competing_score,
                    "displacement_possible": False,
                }

        # Re-sort complete candidate list using updated scores + deterministic tie-break
        if self.baseline_strategy == "adaptive_penalty":
            re_ranked = sorted(
                sorted_cands,
                key=lambda x: (
                    float(x.get("score", 0.0)),
                    0 if x.get("doc_id") in triggered_set else 1,
                ),
                reverse=True,
            )
        else:
            re_ranked = sorted(sorted_cands, key=lambda x: float(x.get("score", 0.0)), reverse=True)

        self.last_triggered = any_triggered
        self.last_audit_details = {
            "strategy": self.baseline_strategy,
            "alpha": self.alpha,
            "beta": self.beta,
            "min_displacement_margin": self.min_displacement_margin,
            "use_local": self.use_local,
            "use_cross": self.use_cross,
            "cross_client_std": cross_std,
            "cross_signal_normalized": cross_norm,
            "cross_triggered": cross_triggered,
            "num_clients_responding": len(client_top1),
            "best_competing_score": best_competing_score,
            "displacement_possible": best_competing_score is not None,
            "triggered_doc_ids": triggered_doc_ids,
            "per_doc": per_doc_audit,
        }
        return re_ranked, any_triggered

    def reset_stats(self) -> None:
        """Reset inspection, demotion, and audit statistics."""
        self.total_inspections = 0
        self.total_demotions = 0
        self.last_triggered = False
        self.last_audit_details = {}
