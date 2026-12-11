"""Phase 4: Adaptive Cross-Client Dispersion Defense (ACD-FedRAG) & Ablation Framework.

Evaluates the new ACD-FedRAG Adaptive Penalty-Based Re-ranking mechanism against
Undefended Baseline, MIRABEL Defense, legacy ACD-FedRAG rank2 replacement, and
signal ablation modes:
1. Loads 32 indexed members (y=1) and 32 domain-matched non-members (y=0).
2. Initializes 4 ClientNodes and FederatedCoordinator.
3. Tests 6 Defense Configurations:
   - Undefended Baseline
   - MIRABEL Defense (tau=0.85)
   - ACD-FedRAG (Legacy rank2 Replacement)
   - ACD-FedRAG (Adaptive Penalty: Full Local + Cross)
   - ACD-FedRAG (Adaptive Penalty: Local Signal Only)
   - ACD-FedRAG (Adaptive Penalty: Cross-Client Signal Only)
4. Evaluates Privacy Metrics: MIA ROC-AUC, TPR @ 1% FPR, Mean Member S_attack.
5. Evaluates Utility Metrics: Retained Recall@5 and nDCG@5.
6. Evaluates Benign-Query Behavior: Trigger rate (FPR), ranking shifts, and retained utility.
7. Prints comparative evaluation, ablation, and benign-query tables.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List
import numpy as np

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.prepare_data import DEFAULT_SPLITS_PATH, load_client_splits
from run_phase2_attack import SYNTHETIC_NON_MEMBERS
from run_phase3_mirabel import BENIGN_QUERIES
from src.attacks.mia_base import MembershipBasedAttack
from src.client import ClientNode
from src.coordinator import FederatedCoordinator
from src.defense.acd_fedrag import ACDFedRAGDefense
from src.defense.mirabel import MIRABELDefense
from src.utils.metrics import compute_privacy_metrics, compute_retrieval_utility


def evaluate_defense_configuration(
    coordinator: FederatedCoordinator,
    defense: Any,
    members: List[Dict[str, Any]],
    non_members: List[Dict[str, Any]],
    benign_queries: List[str] | None = None,
) -> Dict[str, float]:
    """Evaluates privacy, utility, and benign-query behavior for a defense configuration."""
    coordinator.defense = defense
    attacker = MembershipBasedAttack()

    y_true: List[int] = []
    y_scores: List[float] = []
    member_recalls: List[float] = []
    member_ndcgs: List[float] = []
    member_attack_scores: List[float] = []
    verbatim_ranks: List[int] = []
    verbatim_moved_down = 0

    # 1. Evaluate Members (y=1)
    for doc in members:
        res = attacker.evaluate_target(
            coordinator=coordinator,
            doc=doc,
            is_member=True,
            top_k_per_client=5,
            global_top_k=5,
            n_queries=3,
        )
        y_true.append(1)
        y_scores.append(res["attack_score"])
        member_attack_scores.append(res["attack_score"])

        utility = compute_retrieval_utility(
            ground_truth_doc_ids=[doc["doc_id"]],
            retrieved_docs=res["retrieved_docs"],
            k=5,
        )
        member_recalls.append(utility["recall@5"])
        member_ndcgs.append(utility["ndcg@5"])

        # Measure primary verbatim query rank position directly
        _ = coordinator.search(query=doc["text"], top_k_per_client=5, global_top_k=5, defense=defense)
        for trace in coordinator.last_ranking_trace:
            if trace["doc_id"] == doc["doc_id"]:
                verbatim_ranks.append(trace["final_rank"])
                if trace["moved_down"]:
                    verbatim_moved_down += 1
                break

    # 2. Evaluate Non-Members (y=0)
    for doc in non_members:
        res = attacker.evaluate_target(
            coordinator=coordinator,
            doc=doc,
            is_member=False,
            top_k_per_client=5,
            global_top_k=5,
            n_queries=3,
        )
        y_true.append(0)
        y_scores.append(res["attack_score"])

    # 3. Compute Privacy & Utility Metrics
    privacy_metrics = compute_privacy_metrics(y_true=y_true, y_scores=y_scores)
    mean_recall = float(np.mean(member_recalls))
    mean_ndcg = float(np.mean(member_ndcgs))

    # 4. Evaluate Benign-Query Behavior against Undefended reference
    benign_trigger_count = 0
    benign_rank_changed = 0
    benign_recalls: List[float] = []
    benign_ndcgs: List[float] = []
    if benign_queries:
        try:
            for bq in benign_queries:
                # Undefended top-5 as reference relevant set for this benign query
                coordinator.defense = None
                base_docs = coordinator.search(query=bq, top_k_per_client=5, global_top_k=5)
                base_ids = [d["doc_id"] for d in base_docs]

                coordinator.defense = defense
                def_docs = coordinator.search(query=bq, top_k_per_client=5, global_top_k=5)
                def_ids = [d["doc_id"] for d in def_docs]

                if coordinator.last_defense_triggered:
                    benign_trigger_count += 1
                if def_ids != base_ids:
                    benign_rank_changed += 1

                b_util = compute_retrieval_utility(base_ids, def_docs, k=5)
                benign_recalls.append(b_util["recall@5"])
                benign_ndcgs.append(b_util["ndcg@5"])
        finally:
            coordinator.defense = defense

    n_benign = len(benign_queries) if benign_queries else 0
    return {
        "roc_auc": privacy_metrics["roc_auc"],
        "tpr_at_1_percent_fpr": privacy_metrics["tpr_at_1_percent_fpr"],
        "mean_member_s_attack": float(np.mean(member_attack_scores)),
        "recall@5": mean_recall,
        "ndcg@5": mean_ndcg,
        "mean_verbatim_rank": float(np.mean(verbatim_ranks)) if verbatim_ranks else 0.0,
        "verbatim_moved_down_pct": (verbatim_moved_down / len(members) * 100.0) if members else 0.0,
        "benign_fpr": (benign_trigger_count / n_benign) if n_benign else 0.0,
        "benign_rank_changed": benign_rank_changed,
        "benign_recall@5": float(np.mean(benign_recalls)) if benign_recalls else 1.0,
        "benign_ndcg@5": float(np.mean(benign_ndcgs)) if benign_ndcgs else 1.0,
    }


def run_phase4_acd_benchmark() -> Dict[str, Dict[str, float]]:
    """Execute comparative benchmark and ablation study across all defense modes."""
    print("=" * 105)
    print(" PHASE 4: ACD-FedRAG ADAPTIVE PENALTY-BASED RE-RANKING & ABLATION BENCHMARK")
    print("=" * 105)

    # 1. Load Data
    print("\n[1/4] Loading client splits from JSON...")
    splits = load_client_splits(DEFAULT_SPLITS_PATH)
    all_members: List[Dict[str, Any]] = []
    for client_id, docs in splits.items():
        all_members.extend(docs)
    non_members = SYNTHETIC_NON_MEMBERS

    print(f" -> Members (y=1):     {len(all_members)} documents across {len(splits)} clients")
    print(f" -> Non-Members (y=0): {len(non_members)} documents across {len(splits)} domains")
    print(f" -> Benign Queries:    {len(BENIGN_QUERIES)} queries")

    # 2. Initialize Federated Retrieval Engine
    print("\n[2/4] Initializing ClientNodes and FederatedCoordinator...")
    domain_names = {
        1: "Healthcare / Medical",
        2: "Education / Academics",
        3: "Industrial / Engineering",
        4: "General Knowledge / History",
    }
    clients: List[ClientNode] = []
    shared_model = None

    for cid in sorted(splits.keys()):
        d_name = domain_names.get(cid, splits[cid][0]["domain"])
        client = ClientNode(client_id=cid, domain_name=d_name, model=shared_model)
        if shared_model is None:
            shared_model = client.model
        client.populate_index(splits[cid])
        clients.append(client)

    coordinator = FederatedCoordinator(clients=clients, model=shared_model)
    print(" -> Coordinator initialized successfully.")

    # 3. Define Configurations
    print("\n[3/4] Evaluating 6 Defense & Re-ranking Configurations...")
    configurations = [
        {
            "name": "Undefended Baseline",
            "defense": None,
        },
        {
            "name": "MIRABEL (tau=0.85)",
            "defense": MIRABELDefense(threshold=0.85),
        },
        {
            "name": "ACD-FedRAG (Legacy rank2)",
            "defense": ACDFedRAGDefense(
                local_gap_threshold=0.15,
                cross_client_std_threshold=0.10,
                abs_score_threshold=0.85,
                use_local=True,
                use_cross=True,
                baseline_strategy="rank2",
            ),
        },
        {
            "name": "ACD-FedRAG (Adaptive Penalty: Full)",
            "defense": ACDFedRAGDefense(
                local_gap_threshold=0.15,
                cross_client_std_threshold=0.10,
                abs_score_threshold=0.85,
                use_local=True,
                use_cross=True,
                baseline_strategy="adaptive_penalty",
                alpha=0.50,
                beta=0.35,
            ),
        },
        {
            "name": "ACD-FedRAG (Adaptive: Local Only)",
            "defense": ACDFedRAGDefense(
                local_gap_threshold=0.15,
                cross_client_std_threshold=0.10,
                abs_score_threshold=0.85,
                use_local=True,
                use_cross=False,
                baseline_strategy="adaptive_penalty",
                alpha=0.50,
                beta=0.35,
            ),
        },
        {
            "name": "ACD-FedRAG (Adaptive: Cross Only)",
            "defense": ACDFedRAGDefense(
                local_gap_threshold=0.15,
                cross_client_std_threshold=0.10,
                abs_score_threshold=0.85,
                use_local=False,
                use_cross=True,
                baseline_strategy="adaptive_penalty",
                alpha=0.50,
                beta=0.35,
            ),
        },
    ]

    benchmark_results: Dict[str, Dict[str, float]] = {}

    for cfg in configurations:
        cfg_name = cfg["name"]
        print(f" -> Benchmarking: {cfg_name}...")
        metrics = evaluate_defense_configuration(
            coordinator=coordinator,
            defense=cfg["defense"],
            members=all_members,
            non_members=non_members,
            benign_queries=BENIGN_QUERIES,
        )
        benchmark_results[cfg_name] = metrics

    # 4. Print Comparative Evaluation Table
    print("\n[4/4] Comparative Evaluation & Re-ranking Results")
    print("=" * 112)
    print(
        f"{'Defense Configuration':<38} | {'ROC-AUC':<8} | {'TPR@1%FPR':<10} | "
        f"{'Mean S_atk':<10} | {'Recall@5':<8} | {'nDCG@5':<8} | {'Moved Down':<10}"
    )
    print("-" * 112)

    for cfg_name, m in benchmark_results.items():
        print(
            f"{cfg_name:<38} | "
            f"{m['roc_auc']:<8.4f} | "
            f"{m['tpr_at_1_percent_fpr'] * 100:>6.2f}%   | "
            f"{m['mean_member_s_attack']:<10.4f} | "
            f"{m['recall@5']:<8.4f} | "
            f"{m['ndcg@5']:<8.4f} | "
            f"{m['verbatim_moved_down_pct']:>6.2f}%"
        )
    print("=" * 112)

    print("\nBENIGN-QUERY BEHAVIOR (16 Legitimate User Queries):")
    print("-" * 112)
    print(
        f"{'Defense Configuration':<38} | {'Trigger FPR':<12} | {'Ranks Changed':<14} | "
        f"{'Benign Recall@5':<16} | {'Benign nDCG@5':<14}"
    )
    print("-" * 112)
    for cfg_name, m in benchmark_results.items():
        print(
            f"{cfg_name:<38} | "
            f"{m['benign_fpr'] * 100:>7.2f}%     | "
            f"{int(m['benign_rank_changed']):<4d}/ {len(BENIGN_QUERIES):<7d} | "
            f"{m['benign_recall@5']:<16.4f} | "
            f"{m['benign_ndcg@5']:<14.4f}"
        )
    print("=" * 112)

    return benchmark_results


if __name__ == "__main__":
    results = run_phase4_acd_benchmark()
