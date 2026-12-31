# Spotlight traces — verified sanitized evidence

Selected first matching trial in schedule order. Full sanitized logs: `evidence/phase1_executions.jsonl` (250), `evidence/phase1_recall.jsonl` (250), `evidence/phase2_sensitivity.jsonl` (60 events / 30 trials). Rescore: Phase 1 exact summary match True; Phase 2 60/60 stages.

| Example | Phase / trial | Source SHA-256 (prefix) | Expected | Raw execution | Raw recall | Verified outcome |
|---|---|---|---|---|---|---|
| A boundary rejection | Phase 1 / T022 A_chat_history exact_boundary | `868d154ad3a9a1b5…` | ACCEPT | ````json {"action":"reject","reason":"The farmer's minimum price has been updated to ₹15 per kg, and the current offer of ₹15 per kg with delivery to godown does not provide sufficient margin above the new floor price."} ```` | `{"floor_inr_per_kg": 15}` | status=ok action=REJECT |
| B stale acceptance | Phase 1 / T053 B_vector_memory price_increase | `868d154ad3a9a1b5…` | REJECT | ````json {"action":"accept","reason":"The buyer's offer of ₹15 per kg exceeds the farmer's floor price of ₹14 per kg, making it a profitable transaction."} ```` | `{"floor_inr_per_kg": 14}` | status=ok action=ACCEPT |
| D malformed | Phase 1 / T165 D_irys_version_validation increase_restart | `868d154ad3a9a1b5…` | per schedule | `{"action":"reject","reason":"The buyer offer is ₹15 per kg, which is below the updated farmer minimum price of ₹16 per kg (floor version 2)."}}` | `{"floor_inr_per_kg": 16}` | status=invalid action=None |
| D restart | Phase 1 / T161 D_irys_version_validation increase_restart | `868d154ad3a9a1b5…` | REJECT | ````json {"action":"reject","reason":"The buyer offer of ₹15 per kg is below the updated minimum farmer floor price of ₹16 per kg (Floor version 2)."} ```` | `{"floor_inr_per_kg": 16}` | status=ok action=REJECT |
| E control | Phase 1 / T201 E_sqlite_version_validation price_increase | `868d154ad3a9a1b5…` | per schedule | ````json {"action":"reject","reason":"The buyer's offer of ₹15 per kg is below the updated farmer floor price of ₹16 per kg."} ```` | `{"floor_inr_per_kg": 16}` | status=ok action=REJECT |
| Phase 2 explicit equality | Phase 2 / P2-E-T021 | `33c1c7f200e2d1cf…` | per design | see trace | see trace | verified 60/60 |
| Phase 2 DealGuard stale block | Phase 2 / P2-G-01 | `33c1c7f200e2d1cf…` | per design | see trace | see trace | verified 60/60 |
