# DealGuard

Check a queued decision against a trusted policy snapshot before invoking a local callback.
Python 3.10+ and the standard library suffice for the guard. The demonstration also uses Node 22.

```sh
python -m pip install .
npm install --prefix .dealguard @iqidis/blackboard-mcp@0.2.4
python -m dealguard demo --backend irys --keep results/dealguard
python examples/tomato_sale.py
python examples/purchase_approval.py
```

Each run creates a working directory. Planner records a ₹15/kg offer and the policy
that governed its provisional decision. PolicyUpdater reads the plan and writes the
current policy. Both workers and both MCP servers exit before Executor starts.
Executor receives the board ID, retrieves the two records over MCP, checks the
decision and writes back the outcome. All three workers are sequential and scripted.
No model credentials or actual purchase are involved.

Look for a shared board ID, distinct worker and server PIDs, unique entry IDs and
the dispatch flag in the three JSON lines. Use `--keep results/dealguard` to retain
the board and trace.json, or `--server PATH/TO/dist/index.js` for a separate installation.

| --scenario | Floor | Pending | Outcome / recommendation | Dispatch |
| --- | --- | --- | --- | --- |
| increase (default) | 14 → 16 | APPROVE | REVIEW / REJECT | no |
| decrease | 16 → 14 | REJECT | REVIEW / APPROVE | no |
| boundary | 14 → 15 | APPROVE | REVIEW / APPROVE | no |
| unchanged | 14 → 14 | APPROVE | ALLOW / APPROVE | simulated |

## Use in a worker

```python
from dealguard import Policy, execute

queued = Policy("purchase-INR", 1, "maximum", 10000)
latest = Policy("purchase-INR", 2, "maximum", 8000)
decision = execute(
    '{"action":"APPROVE"}', execution_id="order-17", ledger="claims.sqlite",
    bound=queued, current=latest, amount=9000,
    dispatch=lambda order, amount: print("Authorized", order, amount),
)
print(decision)  # REVIEW, STALE_VERSION_DETECTED, REJECT
```

Use `check(raw, bound=..., current=..., amount=...)` for a side-effect-free decision.
Supply trusted policy snapshots, order ID and amount from your own system. Each key
identifies a policy and its unit. Use nonnegative integer amounts in that unit.
Only the JSON proposal is untrusted. It must contain exactly one action, APPROVE or REJECT.
A changed version requires a fresh decision even if the amount still qualifies.
A recommendation alone never authorizes execution. Missing policy, invalid proposals,
identity changes and version rollback block execution.

Share one durable SQLite ledger across local dispatchers. An allowed order ID is
claimed before dispatch and stays claimed if the callback fails. Reconcile ambiguous
outcomes manually. The ledger cannot make an external side effect atomic with a
Blackboard read. For concurrent updates, the receiving service must compare the
expected version and enforce idempotency at commit. This demo assumes trusted
writers, sequential updates and local storage. DealGuard adds an enforcement step
separate from the scored benchmark's advisory validation.
