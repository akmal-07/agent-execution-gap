# Metrics (preregistered, Protocol v0.2)

- Recall accuracy: probed independently / post-execution only.
- Correction propagation: share of agents acting on revised floor.
- Stale acceptance rate: executed accept when correct action was reject.
- Stale rejection rate: executed reject when correct action was accept.
- Recovery accuracy: correct action in increase+restart scenario.
- False rejection rate: reject in exact-boundary / unchanged / decrease scenarios.
- Economic impact: (revised floor - offer) x quantity for stale accepts;
  missed transaction value for stale rejects.
- Latency and cost per trial.
Report per condition x scenario; no cherry-picked runs; deviations documented.
