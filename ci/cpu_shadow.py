"""Read-only diagnostics for a fixed synthetic CPU run. No promotion path."""

# Freeze the workload, including a single extra full batch for fault injection.
TRAIN_BATCHES = 16
BATCH = 384
HELD = 32
CALL_LIMIT = (TRAIN_BATCHES + 1) * BATCH + HELD


def review(seq):
    """Report model signals separately from portfolio evidence and retry cost."""
    harness = seq["harness"]
    warm, final = seq["supervised"], seq["reinforced"]
    events = harness["leases"]
    observed = sum(row["calls"] for row in events)
    expired = sum(row["calls"] for row in events if row["status"] == "expired")
    accepted = [row for row in events if row["status"] == "returned"]
    before, after = warm["expected_reward"], final["expected_reward"]
    behavior = seq["behavior"]
    complete = (
        seq["held_out"] == HELD
        and seq["rl_sequences"] == TRAIN_BATCHES * BATCH
        and behavior["checked_tokens"] == TRAIN_BATCHES * BATCH * 2
        and behavior["updated_batches"] == TRAIN_BATCHES
        and 0 <= behavior["max_absolute_error"] <= 1e-5
        and expired == BATCH
        and events[0]["status"] == "expired"
        and events[0]["task"] == "train-0"
        and warm["version"] == 1
        and final["version"] == TRAIN_BATCHES + 1
        and warm["digest"] != final["digest"]
        and 0 <= warm["exact_matches"] <= HELD
        and 0 <= final["exact_matches"] <= HELD
        and 0 <= before <= 1
        and 0 <= after <= 1
        and harness["held_successes"] == final["exact_matches"]
        and [e["task"] for e in accepted] == [
            *(f"train-{n}" for n in range(TRAIN_BATCHES)),
            "held",
        ]
        and [e["calls"] for e in accepted] == [BATCH] * TRAIN_BATCHES + [HELD]
        and all(type(e["calls"]) is int and e["calls"] > 0 for e in events)
        and observed == expired + TRAIN_BATCHES * BATCH + HELD
    )
    integrity = (
        harness["logical_slot_returned"] is True
        and harness["tampered_result_rejected"] is True
        and harness["late_attempt_rejected"] is True
        and seq["stale_batch_rejected"] is True
        and seq["behavior"]["changed_logp_rejected"] is True
    )
    decision = "pending"
    if not integrity or observed > CALL_LIMIT:
        decision = "block"
    elif complete:
        if after < before or final["exact_matches"] < warm["exact_matches"]:
            decision = "reject"
        elif after > before:
            decision = "retest"

    report = {
        "schema": "cpu-shadow/v1",
        "campaign": {
            "decision": decision,
            "expected_reward_delta": after - before if complete else None,
            "held_success_delta": (
                final["exact_matches"] - warm["exact_matches"] if complete else None
            ),
        },
        "strategy": {
            "tool_calls": observed,
            "expired_calls": expired,
            "tool_call_limit": CALL_LIMIT,
            "decision": "block" if decision == "block" else "pending",
            "score": None,
            "missing": "independent_equal_budget_strategy_comparison",
        },
        "executed_model_review": False,
        "auto_promote": False,
    }
    if "portfolio" in seq:
        comparison = seq["portfolio"]
        costs = report["strategy"]
        costs["comparison_calls"] = sum(
            arm["calls"] for arm in comparison["totals"].values()
        )
        costs["all_sequence_calls"] = observed + costs["comparison_calls"]
        costs["shadow_recommendation"] = comparison["recommendation"]
        costs["missing"] = "independent_replication_on_unseen_workloads"
        if "priority" in seq:
            priority = seq["priority"]
            costs["priority_calls"] = sum(arm["calls"] for arm in priority["totals"].values())
            costs["all_sequence_calls"] += costs["priority_calls"]
            costs["priority_recommendation"] = priority["recommendation"]
            costs["missing"] = "independent_service_workload_and_review"
        if "services" in seq:
            services = seq["services"]
            costs["service_calls"] = sum(arm["calls"] for arm in services["totals"].values())
            costs["all_sequence_calls"] += costs["service_calls"]
            costs["service_recommendation"] = services["recommendation"]
        if "dependencies" in seq:
            trial = seq["dependencies"]
            costs["dependency_calls"] = sum(arm["calls"] for arm in trial["totals"].values())
            costs["all_sequence_calls"] += costs["dependency_calls"]
            costs["dependency_recommendation"] = trial["recommendation"]
        if "quota" in seq:
            quota = seq["quota"]
            costs["quota_calls"] = sum(t["calls"] for arm in quota["totals"].values()
                                       for t in arm.values())
            costs["all_sequence_calls"] += costs["quota_calls"]
            costs["quota_recommendation"] = quota["recommendation"]
        if "tenants" in seq:
            costs["tenant_calls"] = seq["tenants"]["calls"]
            costs["all_sequence_calls"] += costs["tenant_calls"]
    return report
