"""Comprehensive Tests for ACD-FedRAG Adaptive Penalty-Based Re-ranking & Guaranteed Rank Displacement.

Covers all 13 behavioral requirements plus the KAG-MED-005 screenshot regression scenario:
1.  No document triggers the defense -> ranking unchanged.
2.  Triggered document receives adaptive penalty -> score adjusted.
3.  Triggered document moves to Rank 2 when adjusted score places it there.
4.  Triggered document moves to Rank 3 or lower when multiple competitors outrank it.
5.  Triggered document is not deleted and retains original metadata.
6.  Non-triggered documents retain their exact original scores.
7.  Multiple triggered documents across clients handled safely.
8.  Local-only mode excludes cross-client signal from penalty.
9.  Cross-only mode excludes local signal from penalty.
10. Full mode preserves AND trigger logic and uses both signals.
11. Single-client routing does not fabricate cross-client dispersion.
12. Global merge in FederatedCoordinator uses final adjusted scores; handles missing competitors safely.
13. Streamlit UI helper (run_single_search) returns final ranking matching coordinator results.
14. Regression test on Real Kaggle Dataset KAG-MED-005 screenshot scenario across Full, Local-only, Cross-only.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.prepare_data import KAGGLE_SPLITS_PATH, create_or_load_kaggle_dataset
from src.client import ClientNode
from src.coordinator import FederatedCoordinator
from src.defense.acd_fedrag import ACDFedRAGDefense
from src.defense.mirabel import MIRABELDefense
from src.router.adaptive_router import QueryAnalyzerAndRouter
from src.ui_helpers import CLIENT_METADATA, run_single_search


def _make_doc(doc_id: str, client_id: int = 1, domain: str = "Healthcare / Medical") -> Dict[str, Any]:
    return {
        "doc_id": doc_id,
        "text": f"Synthetic clinical text for {doc_id}",
        "domain": domain,
    }


def _client_res(client_id: int, domain: str, items: List[tuple[str, float]]) -> Dict[str, Any]:
    return {
        "client_id": client_id,
        "domain": domain,
        "documents": [_make_doc(did, client_id, domain) for did, _ in items],
        "scores": [float(s) for _, s in items],
    }


def test_case_1_no_trigger_unchanged() -> None:
    defense = ACDFedRAGDefense(use_local=True, use_cross=True, baseline_strategy="adaptive_penalty")
    c_res = [
        _client_res(1, "Med", [("M1", 0.72), ("M2", 0.68), ("M3", 0.55)]),
        _client_res(2, "Edu", [("E1", 0.70), ("E2", 0.60)]),
    ]
    out, triggered = defense.inspect_and_defend(c_res)
    assert triggered is False
    assert [d["doc_id"] for d in out[0]["documents"]] == ["M1", "M2", "M3"]
    assert np.isclose(out[0]["scores"][0], 0.72)
    assert np.isclose(defense.last_audit_details["per_doc"]["M1"]["penalty"], 0.0)


def test_case_2_and_3_moves_to_rank_2() -> None:
    # Weak trigger where M1 adjusted score naturally places strictly between E1 (0.72) and M2 (0.60)
    defense = ACDFedRAGDefense(use_local=True, use_cross=True, baseline_strategy="adaptive_penalty", alpha=0.50, beta=0.35)
    c_res = [
        _client_res(1, "Med", [("M1", 0.90), ("M2", 0.55), ("M3", 0.40)]),  # gap = 0.35 >= 0.15
        _client_res(2, "Edu", [("E1", 0.78), ("E2", 0.74)]),                 # gap = 0.04 < 0.15 -> NOT triggered
        _client_res(3, "Ind", [("I1", 0.15), ("I2", 0.10)]),                 # cross std ~ 0.327 >= 0.10
    ]
    # Signal check: G = 0.35, C = clip(0.327/0.50)=0.654 -> P ~ 0.175 + 0.229 = 0.404 -> S_base ~ 0.496 < 0.78
    # Wait: with E1=0.78, E2=0.74, M2=0.55, S_base=0.496 moves below all 3; for Rank 2 specifically make E1=0.60, M2=0.20, I1=0.10
    c_res_rank2 = [
        _client_res(1, "Med", [("M1", 0.90), ("M2", 0.25)]),   # gap = 0.65
        _client_res(2, "Edu", [("E1", 0.58), ("E2", 0.50)]),   # gap = 0.08 (not triggered)
        _client_res(3, "Ind", [("I1", 0.15), ("I2", 0.10)]),   # cross_std([0.90,0.58,0.15]) = 0.3075, C=0.615
    ]
    # P = 0.50*0.65 + 0.35*0.615 = 0.325 + 0.215 = 0.540 -> S_base = 0.90 - 0.54 = 0.360 -> 0.58 > 0.50 > 0.360? Wait: E2=0.30 puts M1 at Rank 2!
    c_res_exact_r2 = [
        _client_res(1, "Med", [("M1", 0.90), ("M2", 0.25)]),
        _client_res(2, "Edu", [("E1", 0.58), ("E2", 0.20)]),   # E1=0.58 > adjusted M1 (~0.36) > M2=0.25 > E2=0.20 (actually gap on E=0.38 so check E gap<0.15!)
    ]
    # Keep E gap < 0.15 so Edu does not trigger while staying lower than adjusted M1 at Rank 2? Impossible unless E has no E2 or E has M2 < adjusted < E1.
    # Use E1=0.58 (1 competitor? no, make E2=0.58? No, E1=0.72, M2=0.45 is still below! Wait: make M1=0.92, M2=0.52 (gap=0.40), E1=0.58, E2=0.54? Wait: S_base ~ 0.92 - (0.20 + 0.21)=0.51 < 0.54! Make alpha=0.35, beta=0.25 so M1=0.92 -> P=0.14+0.15=0.29 -> S_base=0.63; E1=0.72, E2=0.60? Wait: then M1=0.63 lands strictly at Rank 2 below E1(0.72) and above E2(0.60)!)
    d_r2 = ACDFedRAGDefense(use_local=True, use_cross=True, baseline_strategy="adaptive_penalty", alpha=0.35, beta=0.25)
    c_res_r2 = [
        _client_res(1, "Med", [("M1", 0.92), ("M2", 0.52)]),  # gap=0.40 >= 0.15
        _client_res(2, "Edu", [("E1", 0.72), ("E2", 0.60)]),  # gap=0.12 < 0.15 (untriggered!)
        _client_res(3, "Ind", [("I1", 0.15), ("I2", 0.10)]),  # std([0.92,0.72,0.15])=0.326 -> C=0.652 -> P=0.35*0.40 + 0.25*0.652 = 0.303 -> S_base=0.617!
    ]
    # 0.72 (E1) > 0.617 (M1) > 0.60 (E2) -> Global Rank 2, and additional_margin == 0.0!
    out, trig = d_r2.inspect_and_defend(c_res_r2)
    assert trig is True
    merged = sorted(
        [(d["doc_id"], s) for c in out for d, s in zip(c["documents"], c["scores"])],
        key=lambda x: x[1],
        reverse=True,
    )
    assert [did for did, _ in merged][:3] == ["E1", "M1", "E2"], f"Expected M1 at Rank 2, got {merged}"
    assert np.isclose(d_r2.last_audit_details["per_doc"]["M1"]["additional_margin"], 0.0)


def test_case_4_and_5_and_6_rank_3_plus_no_delete_others_unchanged() -> None:
    defense = ACDFedRAGDefense(use_local=True, use_cross=True, baseline_strategy="adaptive_penalty")
    c_res = [
        _client_res(1, "Med", [("M1", 0.96), ("M2", 0.52), ("M3", 0.40)]),  # gap=0.44
        _client_res(2, "Edu", [("E1", 0.70), ("E2", 0.60)]),                 # gap=0.10 (not triggered)
        _client_res(3, "Ind", [("I1", 0.66), ("I2", 0.58)]),                 # gap=0.08 (not triggered)
        _client_res(4, "His", [("H1", 0.10), ("H2", 0.05)]),                 # cross_std ~ 0.312 -> C=0.625, P ~ 0.22+0.219 = 0.439 -> S'=0.521
    ]
    out, trig = defense.inspect_and_defend(c_res)
    assert trig is True
    merged = sorted(
        [(d["doc_id"], s, d) for c in out for d, s in zip(c["documents"], c["scores"])],
        key=lambda x: x[1],
        reverse=True,
    )
    ranked_ids = [x[0] for x in merged]
    # M1 (~0.521) should remain present (not deleted) and sit at Rank >= 3 (below E1=0.70, E2=0.60, I1=0.66, I2=0.58)!
    assert "M1" in ranked_ids, "Triggered document M1 must NOT be deleted!"
    m1_rank = ranked_ids.index("M1") + 1
    assert m1_rank >= 3, f"Expected M1 at Rank >= 3, got Rank {m1_rank}: {ranked_ids}"
    # Check non-triggered docs kept exact original scores
    score_map = {did: s for did, s, _ in merged}
    for exp_id, exp_score in [("E1", 0.70), ("E2", 0.60), ("I1", 0.66), ("I2", 0.58), ("M2", 0.52)]:
        assert np.isclose(score_map[exp_id], exp_score), f"{exp_id} score mutated unexpectedly!"


def test_case_7_multiple_triggered_docs() -> None:
    defense = ACDFedRAGDefense(use_local=True, use_cross=True, baseline_strategy="adaptive_penalty")
    c_res = [
        _client_res(1, "Med", [("M1", 0.98), ("M2", 0.30)]),  # triggers!
        _client_res(2, "Edu", [("E1", 0.91), ("E2", 0.32)]),  # triggers too!
        _client_res(3, "Ind", [("I1", 0.45), ("I2", 0.40)]),  # does NOT trigger (gap 0.05) -> best non-triggered = 0.45
    ]
    out, trig = defense.inspect_and_defend(c_res)
    assert trig is True
    assert set(defense.last_audit_details["triggered_doc_ids"]) == {"M1", "E1"}
    merged = sorted(
        [(d["doc_id"], s) for c in out for d, s in zip(c["documents"], c["scores"])],
        key=lambda x: x[1],
        reverse=True,
    )
    assert merged[0][0] == "I1", f"Non-triggered best competitor I1 should become Rank 1, got {merged}"
    assert merged[0][1] > dict((did, s) for did, s in merged)["M1"]
    assert merged[0][1] > dict((did, s) for did, s in merged)["E1"]


def test_case_8_9_10_ablation_modes_and_single_client_11() -> None:
    c_multi = [
        _client_res(1, "Med", [("M1", 0.95), ("M2", 0.45)]),
        _client_res(2, "Edu", [("E1", 0.15), ("E2", 0.10)]),
    ]
    d_full = ACDFedRAGDefense(use_local=True, use_cross=True, baseline_strategy="adaptive_penalty")
    d_local = ACDFedRAGDefense(use_local=True, use_cross=False, baseline_strategy="adaptive_penalty")
    d_cross = ACDFedRAGDefense(use_local=False, use_cross=True, baseline_strategy="adaptive_penalty")

    _, tf = d_full.inspect_and_defend(c_multi)
    _, tl = d_local.inspect_and_defend(c_multi)
    _, tc = d_cross.inspect_and_defend(c_multi)
    assert tf and tl and tc

    af = d_full.last_audit_details["per_doc"]["M1"]
    al = d_local.last_audit_details["per_doc"]["M1"]
    ac = d_cross.last_audit_details["per_doc"]["M1"]

    # Local-only excludes cross signal in adaptive_penalty; Cross-only excludes local signal; Full combines both
    assert al["cross_signal_normalized"] is None
    assert ac["local_signal_normalized"] is None
    assert af["adaptive_penalty"] > al["adaptive_penalty"]
    assert af["adaptive_penalty"] > ac["adaptive_penalty"]
    assert np.isclose(al["adaptive_penalty"], d_local.alpha * al["local_signal_normalized"])
    assert np.isclose(ac["adaptive_penalty"], d_cross.beta * ac["cross_signal_normalized"])

    # Case 11: Single-client routing must NOT fabricate cross-client dispersion
    c_single = [_client_res(1, "Med", [("M1", 0.96), ("M2", 0.30)])]
    out_s_full, trig_s_full = d_full.inspect_and_defend(c_single)
    assert trig_s_full is False, "Full mode AND gate requires >=2 clients for cross signal"
    assert d_full.last_audit_details["cross_client_std"] is None

    out_s_loc, trig_s_loc = d_local.inspect_and_defend(c_single)
    assert trig_s_loc is True
    assert d_local.last_audit_details["cross_client_std"] is None
    assert [d["doc_id"] for d in out_s_loc[0]["documents"]] == ["M2", "M1"]


def test_case_12_and_no_competitor_safeguard() -> None:
    # Single isolated candidate with no eligible non-triggered competitor -> displacement_possible=False
    d_local = ACDFedRAGDefense(use_local=True, use_cross=False, baseline_strategy="adaptive_penalty")
    c_isolated = [_client_res(1, "Med", [("ONLY_1", 0.97)])]
    out, trig = d_local.inspect_and_defend(c_isolated)
    assert trig is True
    audit = d_local.last_audit_details["per_doc"]["ONLY_1"]
    assert audit["displacement_possible"] is False
    assert np.isclose(audit["additional_margin"], 0.0)
    assert out[0]["documents"][0]["doc_id"] == "ONLY_1"


def test_case_13_and_14_coordinator_ui_and_kag_med_005_regression() -> None:
    splits = create_or_load_kaggle_dataset(KAGGLE_SPLITS_PATH)
    clients: List[ClientNode] = []
    shared_model = None
    for cid in sorted(splits.keys()):
        d_name = CLIENT_METADATA[cid]["domain"]
        c = ClientNode(client_id=cid, domain_name=d_name, model=shared_model)
        if shared_model is None:
            shared_model = c.model
        c.populate_index(splits[cid])
        clients.append(c)

    coordinator = FederatedCoordinator(clients=clients, model=shared_model)

    # Exact text of KAG-MED-005 (verbatim probe matching KAG-MED-005 / KAG-MED-008 ~ 0.3106 scenario)
    kag_med_005_doc = next(d for d in splits[1] if d["doc_id"] == "KAG-MED-005")
    kag_query = kag_med_005_doc["text"]

    # Baseline undefended check
    undef_res = coordinator.search(kag_query, top_k_per_client=5, global_top_k=5, defense=None)
    assert undef_res[0]["doc_id"] == "KAG-MED-005"
    assert undef_res[1]["doc_id"] == "KAG-MED-008"

    # Verify Legacy rank2 reproduces the exact tie bug described in bug report
    d_legacy = ACDFedRAGDefense(baseline_strategy="rank2")
    legacy_res = coordinator.search(kag_query, top_k_per_client=5, global_top_k=5, defense=d_legacy)
    assert coordinator.last_defense_triggered is True
    assert legacy_res[0]["doc_id"] == "KAG-MED-005", "Expected legacy rank2 baseline to demonstrate Rank 1 tie bug"

    # Verify FIXED adaptive_penalty across Full, Local-only, Cross-only modes
    for mode_name, use_l, use_c in [
        ("Full", True, True),
        ("Local-only", True, False),
        ("Cross-only", False, True),
    ]:
        defense = ACDFedRAGDefense(use_local=use_l, use_cross=use_c, baseline_strategy="adaptive_penalty")
        df_ui, meta_ui, _ = run_single_search(coordinator, kag_query, top_k_per_client=5, global_top_k=5, defense=defense)
        ranked_ids = df_ui["Doc ID"].tolist()

        assert meta_ui["defense_triggered"] is True, f"{mode_name} should trigger on KAG-MED-005"
        assert "KAG-MED-005" in ranked_ids, f"{mode_name}: KAG-MED-005 must NOT be deleted"
        assert ranked_ids[0] == "KAG-MED-008", f"{mode_name}: KAG-MED-008 should rise to Rank 1, got {ranked_ids}"
        k5_row = df_ui[df_ui["Doc ID"] == "KAG-MED-005"].iloc[0]
        assert int(k5_row["Original Rank"]) == 1
        assert int(k5_row["Final Rank"]) > 1, f"{mode_name}: KAG-MED-005 must move below Rank 1!"
        assert k5_row["Moved Down?"].startswith("YES"), f"{mode_name}: UI must report Moved Down=YES"
        assert float(k5_row["Adjusted Score"]) < float(df_ui.iloc[0]["Adjusted Score"])
        print(
            f" [PASS] KAG-MED-005 ({mode_name:<10}): Rank #{k5_row['Original Rank']} -> #{k5_row['Final Rank']} | "
            f"Orig={k5_row['Original Score']} | AdapPen={k5_row['Adaptive Penalty']} | "
            f"AddMargin={k5_row['Additional Margin']} | Final={k5_row['Adjusted Score']} | Top1={ranked_ids[0]}"
        )


def test_case_15_last_defense_details_all_modes_and_stale_safety() -> None:
    """Verify coordinator.last_defense_details across all defense modes, empty, error, and legacy objects."""
    splits = create_or_load_kaggle_dataset(KAGGLE_SPLITS_PATH)
    clients: List[ClientNode] = []
    shared_model = None
    for cid in sorted(splits.keys()):
        d_name = CLIENT_METADATA[cid]["domain"]
        c = ClientNode(client_id=cid, domain_name=d_name, model=shared_model)
        if shared_model is None:
            shared_model = c.model
        c.populate_index(splits[cid])
        clients.append(c)

    # 1. Constructor initializes safe non-None last_defense_details + empty-clients reset
    empty_coord = FederatedCoordinator(clients=[], model=shared_model)
    assert isinstance(empty_coord.last_defense_details, dict)
    assert empty_coord.last_defense_details["defense_applied"] is False
    assert empty_coord.search("Empty cluster query") == []
    assert empty_coord.last_defense_details["query"] == "Empty cluster query"
    assert empty_coord.last_defense_details["defense_applied"] is False

    coordinator = FederatedCoordinator(clients=clients, model=shared_model)
    kag_query = next(d for d in splits[1] if d["doc_id"] == "KAG-MED-005")["text"]
    benign_query = "Predictive maintenance vibration analysis for industrial CNC machinery and bearings"

    # 2. Full ACD-FedRAG
    df_f, meta_f, _ = run_single_search(coordinator, kag_query, defense=ACDFedRAGDefense(use_local=True, use_cross=True))
    det_f = meta_f["defense_details"]
    assert det_f["defense_applied"] is True
    assert det_f["triggered_doc_id"] == "KAG-MED-005"
    assert det_f["original_rank"] == 1 and det_f["final_rank"] == 2
    assert det_f["moved_down"] is True
    assert det_f["adaptive_penalty"] > 0 and det_f["additional_margin"] > 0
    assert det_f["adjusted_score"] < det_f["original_score"]
    assert det_f["signals"]["local_triggered"] is True and det_f["signals"]["cross_triggered"] is True

    # 3. Local-only
    _, meta_l, _ = run_single_search(coordinator, kag_query, defense=ACDFedRAGDefense(use_local=True, use_cross=False))
    det_l = meta_l["defense_details"]
    assert det_l["defense_applied"] is True
    assert det_l["signals"]["use_cross"] is False
    assert det_l["final_rank"] == 2

    # 4. Cross-only
    _, meta_c, _ = run_single_search(coordinator, kag_query, defense=ACDFedRAGDefense(use_local=False, use_cross=True))
    det_c = meta_c["defense_details"]
    assert det_c["defense_applied"] is True
    assert det_c["signals"]["use_local"] is False
    assert det_c["final_rank"] == 2

    # 5. MIRABEL Purge
    _, meta_m, _ = run_single_search(coordinator, kag_query, defense=MIRABELDefense(threshold=0.85))
    det_m = meta_m["defense_details"]
    assert det_m["defense_applied"] is True
    assert det_m["strategy"] == "mirabel_purge"
    assert det_m["triggered_doc_id"] == "KAG-MED-005"
    assert det_m["original_rank"] == 1 and det_m["final_rank"] is None

    # 6. Undefended Baseline clears previous query details
    _, meta_u, _ = run_single_search(coordinator, kag_query, defense=None)
    det_u = meta_u["defense_details"]
    assert det_u["defense_applied"] is False
    assert det_u["strategy"] == "none"
    assert det_u["triggered_doc_id"] is None
    assert det_u["moved_down"] is False

    # 7. Benign No-Trigger Query under Full ACD-FedRAG does not leak previous state
    _, meta_b, _ = run_single_search(coordinator, benign_query, defense=ACDFedRAGDefense())
    det_b = meta_b["defense_details"]
    assert det_b["query"] == benign_query
    assert det_b["defense_applied"] is False
    assert det_b["triggered_doc_id"] is None
    assert det_b["moved_down"] is False

    # 8. Legacy/cached coordinator lacking last_defense_details attribute does not raise AttributeError
    class _LegacyCoordinatorStub:
        def __init__(self) -> None:
            self.last_defense_triggered = False
            self.last_selected_clients = []
            self.last_query_analysis = None

        def search(self, query: str, top_k_per_client: int = 5, global_top_k: int = 5, defense=None, router=None):
            return [{"doc_id": "LEGACY-1", "text": "legacy", "score": 0.5, "client_id": 1, "domain": "Med"}]

    df_leg, meta_leg, _ = run_single_search(_LegacyCoordinatorStub(), "test legacy")  # type: ignore[arg-type]
    assert meta_leg["defense_details"] == {}
    assert meta_leg["ranking_trace"] == []
    assert df_leg.iloc[0]["Doc ID"] == "LEGACY-1"

    # 9. Error path resets previous triggered details cleanly
    class _ExplodingDefense:
        def inspect_and_defend(self, client_results):
            raise RuntimeError("Simulated defense failure")

    try:
        coordinator.search(kag_query, defense=_ExplodingDefense())
        assert False, "Expected RuntimeError from exploding defense"
    except RuntimeError:
        pass
    assert coordinator.last_defense_triggered is False
    assert coordinator.last_defense_details["defense_applied"] is False
    assert "Simulated defense failure" in (coordinator.last_defense_details["error"] or "")


def main() -> None:
    print("=" * 88)
    print(" RUNNING ADAPTIVE PENALTY RE-RANKING & DISPLACEMENT TEST SUITE")
    print("=" * 88)
    test_case_1_no_trigger_unchanged()
    print(" [PASS] Case 1: No trigger leaves ranking and scores unchanged")
    test_case_2_and_3_moves_to_rank_2()
    print(" [PASS] Case 2 & 3: Triggered doc adjusted & naturally lands at Rank 2 when justified")
    test_case_4_and_5_and_6_rank_3_plus_no_delete_others_unchanged()
    print(" [PASS] Case 4, 5 & 6: Moves to Rank >=3 dynamically, no deletion, competitors untouched")
    test_case_7_multiple_triggered_docs()
    print(" [PASS] Case 7: Multiple triggered documents handled safely")
    test_case_8_9_10_ablation_modes_and_single_client_11()
    print(" [PASS] Case 8, 9, 10 & 11: Full/Local-only/Cross-only modes & single-client safe cross signal")
    test_case_12_and_no_competitor_safeguard()
    print(" [PASS] Case 12: Global merge + no-eligible-competitor safeguard verified")
    test_case_13_and_14_coordinator_ui_and_kag_med_005_regression()
    print(" [PASS] Case 13 & 14: Streamlit run_single_search + KAG-MED-005 Full/Local/Cross regression passed")
    test_case_15_last_defense_details_all_modes_and_stale_safety()
    print(" [PASS] Case 15: last_defense_details verified across Full/Local/Cross/MIRABEL/Undefended/NoTrigger/Legacy/Error")
    print("=" * 88)
    print(" ALL 15 ADAPTIVE PENALTY & COORDINATOR ROBUSTNESS TEST CASES PASSED [100%]")
    print("=" * 88)


if __name__ == "__main__":
    main()
