#!/usr/bin/env bash
set -euo pipefail
# Only the copied source and synthetic workload enter the network.
tag="ray-cpu-${GITHUB_RUN_ID:-$$}"
net="$tag-net"
head="$tag-head"
worker="$tag-worker"
cleanup() {
  for node in "$worker" "$head"; do
    docker rm -f "$node" >/dev/null 2>&1 || true
  done
  docker network rm "$net" >/dev/null 2>&1 || true
}
docker build -t "$tag" -f ci/cpu.Dockerfile .
docker network create --internal "$net"
trap cleanup EXIT
for node in "$head" "$worker"; do
  docker run -d --name "$node" --network "$net" --shm-size=512m \
    --cpus=1 --memory=3g "$tag" sleep infinity
done
ip_of() {
  docker inspect -f '{{range.NetworkSettings.Networks}}{{.IPAddress}}{{end}}' "$1"
}
leader_ip="$(ip_of "$head")"
common=(--num-cpus=1 --object-store-memory=134217728 --disable-usage-stats)
docker exec "$head" ray start --head --port=6379 --node-ip-address="$leader_ip" \
  --include-dashboard=false --resources='{"learner":1}' "${common[@]}"
docker exec "$worker" ray start --address="$leader_ip:6379" \
  --node-ip-address="$(ip_of "$worker")" --resources='{"rollout":1,"harness":1}' "${common[@]}"
docker exec -e CPU_TRIAL_WORKER_IP="$(ip_of "$worker")" "$head" python -u cpu_cluster.py | tee cpu-run.log
python3 - <<'PY'
import json
import os
from pathlib import Path

lines = Path("cpu-run.log").read_text().splitlines()
report, = [json.loads(s.removeprefix("CPU_REPORT ")) for s in lines if s.startswith("CPU_REPORT ")]
report["commit"] = os.environ.get("GITHUB_SHA")
Path("cpu-report.json").write_text(json.dumps(report, separators=(",", ":")) + "\n")
if "GITHUB_STEP_SUMMARY" in os.environ:
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as out:
        print("Two Ray nodes in two Docker containers on one CPU runner\n", file=out)
        print("|Stage|Accuracy|Expected reward|\n|---|---:|---:|", file=out)
        for stage in ("initial", "supervised", "reinforced"):
            row = report[stage]
            print(f"|{stage}|{row['accuracy']:.4f}|{row['expected_reward']:.4f}|", file=out)
        seq = report["sequence"]
        print("\nCausal Transformer, two-token synthetic commands\n", file=out)
        print("|Stage|Exact matches|Expected reward|\n|---|---:|---:|", file=out)
        for stage in ("initial", "supervised", "reinforced"):
            row = seq[stage]
            matched = f"{row['exact_matches']}/{seq['held_out']}"
            print(f"|{stage}|{matched}|{row['expected_reward']:.4f}|", file=out)
        peer = seq["peer_monitor"]
        print("Head-to-worker scrape decisions across eight quota windows:", file=out)
        print(" → ".join(peer["decisions"]), file=out)
        from statistics import median
        windows = seq["load_trial"]["windows"]
        print("\n### Closed bursts · median of six window P95s (µs)\n", file=out)
        print("|Phase|Arm|Queue|First token proxy|Complete|", file=out)
        print("|---|---|---|---|---|", file=out)
        for phase in ("steady", "peak", "return"):
            for arm in ("fixed4", "fixed16", "switch"):
                rows = [w["p95_ns"] for w in windows if w["phase"] == phase and w["arm"] == arm]
                values = [str(round(median(col)/1000, 1)) for col in zip(*rows)]
                print("|" + "|".join([phase, arm] + values) + "|", file=out)
        probe = seq["batching"]
        print("\nGreedy CPU decoding, 32 identical prompts per pass. Actor wall time only.", file=out)
        print("Warmups excluded. Repeated timings are diagnostics, not a speedup claim.\n", file=out)
        print("|Batch|Generate calls|Forward calls|Wall ns|\n|---|---|---|---|", file=out)
        for row in probe["samples"][probe["warmup_passes"]:]:
            print("|" + "|".join(map(str, row)) + "|", file=out)
        print(file=out)
        control = seq["direct_control"]
        print("\nDirect vs serialized: matching model versions",
              len(control["checkpoints"]), file=out)
        print("Extra direct control tool calls", control["extra_tool_calls"], file=out)
        transfers = seq["transport"]["batches"]
        print("\nSerialized training batches", len(transfers), file=out)
        print("Accepted payload bytes", sum(t["bytes"] for t in transfers), file=out)
        tools = seq["harness"]
        print("\nVerified tool calls", sum(tools["train_calls"].values()), file=out)
        print("Held-out successes", tools["held_successes"], file=out)
        print("\nConcurrent tool calls, including expired attempts", seq["tenants"]["calls"], file=out)
        trial = seq["portfolio"]
        print("\nPaired scheduling test with a separate tool budget\n", file=out)
        print("|Policy|Calls|Expired|Retries|Succeeded|Protected|", file=out)
        print("|---|---:|---:|---:|---:|---:|", file=out)
        for name, total in trial["totals"].items():
            keys = ("calls", "expired", "retried", "success", "protected")
            print("|" + name + "|" + "|".join(str(total[k]) for k in keys) + "|", file=out)
        print("\nShadow recommendation", trial["recommendation"], file=out)
        services = seq["services"]
        print("\nPaired synthetic services on new tables\n", file=out)
        for name, total in services["totals"].items():
            print(name, total, file=out)
        print("\nService recommendation", services["recommendation"], file=out)
        trial = seq["dependencies"]
        print("\nDependency scheduling, one regression and four new tables\n", file=out)
        for name, total in trial["totals"].items():
            print(name, total, file=out)
        print("Regressions", trial["regressions"], trial["recommendation"], file=out)
        print("\nPer-tenant quota and bypass counts", seq["quota"]["totals"], file=out)
        priority = seq["priority"]
        print("\nHeld-out synthetic tables, separate priority trial\n", file=out)
        print("|Policy|Calls|Expired|Retries|Succeeded|Protected|", file=out)
        print("|---|---:|---:|---:|---:|---:|", file=out)
        for name, total in priority["totals"].items():
            print("|" + name + "|" + "|".join(str(total[k]) for k in keys) + "|", file=out)
        print("\nPriority recommendation", priority["recommendation"], file=out)
PY
