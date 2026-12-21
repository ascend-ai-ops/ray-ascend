# Process capability evidence

Run `python -m ray_ascend.capabilities` from the checkout for a fresh-process
report. For an existing driver or actor, call the following in that process.

```python
from ray_ascend.capabilities import snapshot

report = snapshot()
```

The probe reads package metadata and already loaded Ray registries. It never
calls registration APIs or starts a cluster. A new CLI process will normally
report unknown registry state. A source checkout may have a development
version and no stamped commit. The caller should record the checkout revision.

| Field | Meaning |
| --- | --- |
| distributions | Installed package metadata, independent of runtime imports |
| exported | A callable plugin entry point exists |
| registry_key | The key exists, is absent from a readable registry, or is unknown |
| execution | Requires a separate authorized operation on the intended path |
| device_binding | Requires independent evidence from the scheduler and device |

Record the worker identity, site, timestamp, and expiry outside this report.
Do not reuse a driver's observations as evidence for an actor. Keep HCCL
collectives separate from HCCL and YR tensor transport. Registry keys do
not establish which implementation owns a name or which devices it supports.
A planner must obtain independent evidence before admitting work.

Run `python -m unittest tests.test_capabilities` for local contract checks.

## Collecting a bounded actor survey

Create `ActorSurvey` in the driver with a role-to-actor-ID mapping and a
timeout in milliseconds. Send each actor its own `request(role)` over the
trusted RPC channel. Return the request, role, runtime actor ID and fresh
process snapshot as the `request`, `role`, `actor` and `probe` fields.
Call `summarize` with exactly one response per role. The driver measures
elapsed time on one monotonic clock. Discard the survey on membership
changes, process restarts or timeout. The historical summary carries no
authority to place work or choose a transport. Request IDs correlate
responses within a trusted deployment and do not authenticate peers.

The CPU workflow replaces the rollout actor after twelve policy updates,
checks the retired report and a delayed batch against the new membership,
reloads version 13 from the surviving learner and continues to version 25.
It exercises a controlled actor replacement within one host. The learner
retains its state in memory. Node loss and durable recovery remain untested.

Run `python -m unittest tests.test_capabilities tests.test_actor_survey`
to check scope, duplicate coverage, expiration, and mixed registry states.

## Causal token policy on the same two CPU nodes

After the bandit checks, the learner and replacement rollout actor run a
separate decoder from scratch. The prompt encodes a tool, destination,
context and delimiter. The decoder emits two tokens autoregressively.
Only a fully correct tool and destination pair earns a reward. The test
uses local arithmetic tools on synthetic tables, with no external calls or
downloaded model weights.

The workflow trains on 96 combinations with label-smoothed supervision
and then 16 on-policy REINFORCE updates. Each update uses four independent
samples per training prompt. The learner verifies each
result independently before deriving rewards and rejects stale batches. Versioned checkpoints
transfer over Ray. No checkpoint leaves the containers.

The report keeps 32 disjoint prompt combinations for evaluation. It
records greedy exact matches and the joint probability of the correct
sequence averaged across these prompts. This probability is the expected
binary reward under sampling. The task measures structured copying and
the training pipeline, with no claim of natural language understanding.

## Tool execution and trajectory validation

The rollout actor sends two generated tokens per command. A separate
Harness actor on the rollout node executes sum, minimum, maximum or span
against the selected column of a synthetic table. The two actors share
a container. This process boundary does not provide tenant isolation.
Ray actor IDs identify the participants in a trusted test cluster.

The learner receives the original commands and the execution records
through separate Ray references. It checks the actor IDs, model revision,
checkpoint digest, Harness version, prompt order, command and slot.
A closed-form oracle checks the returned value for every executed command.
A valid but incorrect tool choice earns zero. A mismatched result rejects
the whole batch without changing the policy. Only aggregate counts and
test outcomes go into the Actions artifact.

The final greedy evaluation executes 32 held-out commands. Their results
are checked outside the training path and never fed back to the optimizer.

## Read-only site capacity planning

The standard-library module `ray_ascend.site_plan` accepts a service goal,
a time-limited grant and a site inventory. It makes no calls to a scheduler.
The Ray adapter reads logical capacity and role labels from live node records.
The scheduler fixture maps independent service names and millicores to the
same node and capability types. Pass a trusted collection time in milliseconds
and scope the grant to explicitly allowed node IDs, site and tenant.

The CPU goal requires a learner on one node and a rollout actor with a
co-located tool actor on another. The tool actor shares the worker CPU.
A capacity candidate describes totals only. It cannot prove current free
capacity, device binding, independent failure domains or authorization to run.
Only explicit domain labels support a separate-domain goal.

The driver compares both adapters before starting the existing, separately
configured CPU smoke test. Only this disposable test grants visibility to
all its nodes. The workflow compares projected placement with observed
actor identities and fails on disagreement. It also checks insufficient
CPU, expiration, tenant mismatch and missing failure-domain evidence.
No customer scheduler or physical cluster is contacted.

## Synthetic tool leases and bounded retries

The driver leases one serial tool slot per batch, using its own monotonic
clock. A timed-out call retains the slot until its matching receipt arrives.
An unresolved drain fails the run without reissuing the command. A confirmed
late result permits one retry of the same read-only batch with a new ticket.
The learner accepts only the current ticket and checks the model revision,
producer, executor and trajectory independently.

The first training response is deliberately delayed by 100 ms against a
10 ms lease. The driver drains it, retries the original sample and submits
the late response as a negative test before applying the timely update.
Both attempts count toward tool work. Only one enters training. The report
lists terminal attempts, including the separate held-out batch, and checks
that Ray returns the logical Harness resource after the actor exits.

The in-memory ledger covers a single driver lifetime. It cannot guarantee
recovery from driver loss, physical resource release or exactly-once
execution of side-effecting tools. No side-effecting tools are enabled.

## On-policy evidence and shadow review

The rollout actor sends selected-token log probabilities in a separate Ray
object to the learner. The tool actor receives only the existing command
batch. The learner checks the behavior version and weight digest, then
recomputes each probability on its own causal prefix before using a batch.
The fixed CPU tolerance is 0.00001 in absolute log probability. A changed
value must leave the checkpoint unchanged. Held-out commands supply no
training probabilities. This internal trajectory contract still requires
a separate integration test against the selected AgentRL implementation.

The deterministic shadow review compares the supervised and reinforced
checkpoints, including held-out command regressions. The strategy record
accounts for 16 batches of 384 commands, a maximum of one additional
batch for fault injection, and 32 evaluation commands. This is a command
budget only. The separate scheduling experiment below never contributes to
training or the strategy ledger. No review model is called, no RSI ledger is
modified and no deployment or promotion can be authorized by this report.

## Paired scheduling trial

Freeze the 32 final greedy commands, model and Harness versions, actor identities
and fault schedule before the first call. Reuse this exact input for two
schedulers on the same Harness actor. Each window has eight groups of four
commands and stops when its queue is empty or nine attempts have completed.
Group 1 (zero-based) represents protected work. Both policies drain an expired
call before continuing and allow at most one retry per group.

* The reference retries immediately. The candidate puts retries after new work.
* The steady window has no injected fault. In the transient window the first
  attempts of groups 0 and 1 expire. The persistent window also expires the
  second attempt of group 1 if issued. Reverse policy order in the middle window.
* Charge every command including expired calls. Verify receipts independently.
  Only timely, correct commands count once. Unexpected timeouts, missing
  receipts and unequal costs invalidate the comparison.
* Reject any candidate that loses protected work in any window or loses total
  successes. Otherwise request another trial. No automatic adoption or credit.

The cap is 108 tool calls per arm, separate from the 6,560-call training and
evaluation budget. Equal tool calls do not imply equal wall time or compute.
These are repeated synthetic scheduling windows over the same held-out commands.
They do not constitute independent replication on unseen customer workloads.

## Portable training trajectories

For each training step the rollout actor sends a canonical JSON batch
(`cpu-trajectory/v1`, at most 128 KiB) to the learner. The batch carries the
task, attempt, lease, actor IDs, model version and fingerprint, prompts, actions,
per-token behavior probabilities in log space, and the versioned tool trace.
Only the driver can bind the timely receipt to the learner. Its digest binds
the trace to that observation within this trusted cluster, without authenticating
arbitrary external senders. The learner recomputes rewards and token probabilities
before the optimizer step. An expired attempt, changed receipt, invalid behavior
or repeated checkpoint must leave weights and model version unchanged.

The report records identifiers, byte counts and digests for accepted batches.
It excludes raw trajectories. The held-out evaluation uses the original tool path
and never enters this training interface. This is a local adapter boundary for
future AgentRL integration, with no external trainer, service or Ascend device.

## Same-run transport control

On the same CPU learner, initialize two separate models with the same seed.
Train both independently through supervised warm-up. For each accepted step
the primary model consumes JSON. A second model uses the original Ray objects
from the rollout and tool actors, with the same timely receipt and per-token
behavior. Require identical training outcomes, weights and Adam state before
sending updated weights to the rollout actor. Compare final held-out metrics
with the rollout actor and stop on any divergence.

This control adds one supervised run and 16 optimizer steps. It reuses existing
observations, incurs zero additional tool calls and earns no strategy credit.
It checks transport equivalence in one process. It cannot explain differences
between hosted machines or establish independent generalization. The report
includes the local CPU capability class and thread count for later comparison.

## Priority scheduling on reserved synthetic tables

Keep the earlier fresh-first counterexample. Separately compare immediate retries
with a queue that serves protected groups first, retries protected groups
immediately and defers other retries. Neither scheduler sees the fault plan.
Before either arm runs, freeze eight datasets, command permutations, protected
groups and faults using separate deterministic rankings. Each dataset shifts
table values by 1,000 times its ID and changes the last operand and span.
Table-specific receipts cannot be used for training or other datasets.

Each arm receives eight groups of four per dataset. Stop on queue exhaustion
or nine attempts, with at most one retry per group. Alternate execution order.
Charge timeouts and retries, and reject any loss in a protected group or in
total correct work in any dataset. Each compact event records group, attempt,
correct commands, elapsed nanoseconds and whether the wait expired.

Only the scheduler and tool workloads are new. The model emits the same 32
held-out commands. No inference generalization claim, customer evidence,
automatic promotion or strategy score follows from this synthetic exercise.

## Shared-node tenant exercise

After releasing the training Harness, reserve two half-slots on its Ray node.
Each actor receives only its own 16 held-out commands and a one-use key for
each authorized attempt. In two waves the tenants exchange slow and fast roles.
While one 750 ms synthetic operation is still draining after its 10 ms deadline,
the peer must complete two 40 ms groups. Compare monotonic actor timestamps
on that same node. Verify each response, including late results, before
closing its lease. Only then retry the slow group. Check wrong keys, mismatched
receipts and replayed keys in both directions. Require full logical capacity
to return before completing the trial.

Charge 40 separate tool calls, including eight expired commands. This checks
application-level routing and progress under injected delays. The actors
share a container. It tests neither hostile tenant isolation nor CPU fairness.
No new model prompts, hardware claims or strategic reward result from this test.

### Tenant pause and drain

The synthetic driver owns the admission gate for each tenant. Pause the slow
tenant while its first call has expired but its lease is still active. Reject
new work, a premature resume and a retry before explicit recovery. A matching
terminal receipt moves the gate from draining to paused. Resume with the next
control epoch, ignore a repeated resume and a stale pause, and charge the retry
against the original per-task attempt limit. The other tenant must finish
both groups during the drain interval. The audit records only control epochs,
states, outcomes and the count of terminal receipts.

Control state is local to this test driver. These simulated actions do not
operate on repository pause markers, external schedulers or customer resources.

### Retry authority restart

Before accepting each late receipt the driver starts a short-lived controller.
It commits the paused attempt binding (tenant, epoch, actor and ticket digest)
to a temporary SQLite journal and exits abruptly with code 73. A replacement
refuses early resume and an unrelated terminal receipt. After the driver verifies
the late result, two processes compete for the same retry permission. Exactly
one may consume it. Replaying the receipt cannot rearm a spent permission.
The driver resumes only after these checks and issues one retry as before.

This tests one local controller restart per tenant. The Ray driver, object
references, admission gates and actors survive throughout. A lost response
after spending permission requires reconciliation. There is no guarantee of
exactly-once external effects or recovery from host or driver failure.

### Recovering a missing dispatch or a missing reply

After a single retry permission has been spent, deliberately omit red's retry
request and discard blue's completed reply. Each serial actor has a separate
recovery capability. The driver reconciles the original ticket against the
same actor before acknowledging the lease. For an unstarted attempt, the actor
invalidates the old key before returning a replacement bound to the exact
ticket. A delayed original request must fail. For completed work, fetch the
cached receipt and verify the trace again without another execution. Each
retry starts once. An unrelated capability, missing terminal evidence after
start or unreachable actor cannot authorize another execution.

Only synthetic, read-only tools run in this exercise. Actor-local records are
volatile and scoped to the trial. The faults are injected at the driver, with
no network partition, actor restart or external side effect. The report only
retains decisions and counts. No new retries or strategic credit are added.

### Replacing a tenant executor after losing its reply

For red group 1, store a terminal receipt with a separate Ray actor, then
exit the executor process before replying. Require the driver to observe actor
loss. A separate reader capability seals the record bound to the original
executor and live ticket. Verify its trace under that lease before rotating
the actor identity. Without a matching record, fail the trial and do not
reissue the work. Reject late writes and a read with the writer capability.

The successor receives only red groups 2 and 3, each with a fresh key. Deny
both replay of group 1 and the old key for group 2. Check the two remaining
groups against the successor identity, including peer progress during blue's
timeout. The 40-call budget is unchanged. The volatile receipt holder and
driver must survive. This controlled process exit does not test a power loss,
a network partition, or exactly-once effects on an external system.

### Lost training acknowledgements

At batches 0, 7 and 15 the driver waits for completion and deliberately drops
the learner reply. Recover the original counts and rewards from the live serial
learner using the independently exported packet digest and the current producer,
executor, ticket and receipt binding. Missing evidence stops synchronization.
An unrelated digest must return no result. Only after confirmation, inject a
duplicate and require stale rejection with unchanged model and Adam state.
Compare both digests with the independent direct path before accepting the run.

This single-entry cache is valid only while the same learner and binding are
current. This test covers acknowledgement loss, not learner or host failure.
No extra samples, tools or optimizer steps are budgeted for recovery.

### Planned boundary for a learner failure

After the eighth update (version 9), the driver keeps a CPU checkpoint in
memory and terminates the learner before synchronizing the sampler. A new
Ray learner on the same logical node restores model weights and Adam moments
for both training paths and the last receipt. The driver checks the saved
bytes, original authorization binding and the acknowledged state. A duplicate
of batch 8 must be stale on the replacement, with no change to the recovered
receipt. Verify the actor identity for all 16 batches. Only batches 9 through
16 are applied by the successor. The driver retains no checkpoint in the
uploaded report. The earlier bandit survey identifies the original learner.

Local tests compare all subsequent steps against uninterrupted training. The
Ray trial compares the two restored paths. This tests a controlled process
loss after confirmation, with a surviving driver and sampler. No unconfirmed
update, durable storage or physical node failure is covered.

### Learner exit before acknowledgement and sampler publication

The next trial moves the fault earlier. After applying and comparing batch 8,
the learner deposits a version 9 checkpoint with a separate volatile Ray actor,
then exits without acknowledging the update to the driver. The driver seals
the old writer's record, checks the exported trajectory binding, and restores
the replacement. Without that record the experiment stops. No resubmission
is authorized on an unknown outcome.

Before synchronization, the driver rotates publisher identity only if the
sampler still has the original version 8 weights. Inject a publication tagged
with the retired identity and verify no change. Accept version 9 from the
successor once and reject its duplicate. Identity tags are a routing check
inside a trusted synthetic cluster, not authentication. The driver, sampler
and checkpoint holder survive the injected fault. No external storage, host
failure, or crash before checkpoint deposit is exercised.

### Paired service scheduling on new synthetic tables

Freeze the seed paired-services-20261221-v1, tables 10 through 13 and all
arrival permutations before either arm runs. Each window pairs eight groups
into four services. A service needs two complete four-command groups. Protect
the first pair. Inject two to five first-attempt timeouts respectively, with
one group also failing on retry. The scheduler sees priorities and completed
attempts only. Alternate arm order. Stop after nine groups or an empty queue,
allow one retry per group, and require both arms to spend 36 calls per window.
Reject the candidate on any window losing a protected service or reducing the
total service count. No automatic promotion or strategic reward is possible.

The Ray tool actor operates on fresh operands. Service grouping and fault
patterns change while the model, held commands and Harness remain fixed.
This evaluates scheduling with compound completion criteria. It does not
establish model generalization, customer performance or independent review.

### Dependency-aware dispatch

Retain the rejected protected-first trial. For a separate comparison against
retry-first, freeze the prior regression on table 13 and four new tables 14
through 17 with two to five initial timeouts. Each arm receives nine dispatches
per table with at most one retry per group. The selection function sees only
pending work, prior results, service pairs and remaining slots. Prefer the
protected pair when all its missing groups are pending and fit. Otherwise keep
arrival and immediate retry order among viable ordinary pairs. If none can
finish, use remaining capacity for individual command credit only.

Report the known counterexample separately from the new windows. Reject on
any per-window loss in total services or protected services. Command credit
cannot override that guard. Both trials reuse the frozen model output and
exercise actual Ray tool calls on one host. Neither grants strategic credit.

### Capped tenant turns on a shared Harness

Tables 18–21 pair groups into four services. Red owns pairs 0 and 2 and blue
owns 1 and 3. Each tenant protects its first service. Freeze four dispatches
of four commands per tenant, including at most one retry dispatch. The serial
Ray Harness checks group ownership, batch digest, attempt and budget before
execution. Compare draining one tenant's allowance first with alternating
turns. Rotate starting tenant and policy order. Each tenant uses the same
dependency rule. Reject a loss of complete or protected services for any
tenant in any window, or more than one consecutive bypass for alternating turns.

Count a bypass while the other tenant still has budget. Record both peak
consecutive and cumulative bypasses. Sum peer lease duration separately as
an observed cost, without a timing threshold. Neither measure is end-to-end
latency. This is an application quota on synthetic work, with one trusted
driver. It does not demonstrate security isolation or real customer SLAs.

### Process leases for quota work

Inside the existing worker container, each quota dispatch uses a fresh
Python child for four allowlisted commands. The Harness debits the tenant
before spawn. The child receives bounded synthetic input in a temporary
working directory and a minimal environment. It has CPU time, regular file
output and core dump limits. The entry point is fixed. The process lease
remains held until the parent has waited for the child and removed its
working directory. Only then can a verified late response authorize retry.

For the predeclared delayed cases the child flushes its result, then holds
the lease. Interrupt the child during that hold, retain the original cost,
and give no task credit for its expired response. Check all 64 leases against
window order, ticket attempts, tenant debits and exit codes. No additional
commands enter the comparison. A missing result does not authorize a retry.

This is a lifecycle test for a local process backend, not a security boundary
for hostile programs. It neither creates VMs nor provisions per-tenant
containers. Host failure and arbitrary tool execution are outside its scope.

### CPU quota telemetry

The synthetic Harness actor exposes a dedicated Prometheus registry on an ephemeral
worker loopback port only during the quota trial. A local HTTP probe reads /metrics
at startup, after the first process starts in each window, and after each window
drains. The active gauge tracks leases, not live processes. The four counters
track charged and retry commands, reclaimed and interrupted leases by fixed arm
and synthetic tenant. Retries are included in charges. No task IDs, prompts,
model IDs or device identifiers are labels. Probe time is included in lease time.
Missing observations invalidate the evidence. Counters do not authorize changes.

This tests the Python exporter and HTTP pull path. It does not install a Prometheus
server, Grafana, NPU exporter or tenant access controls. The worker closes the
listener before leaving the experiment. No Docker port is published.
