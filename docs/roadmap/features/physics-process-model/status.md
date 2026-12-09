```toml
name = "Physics-Based Process Model"
status = "proposal"
progress_pct = 0
description = """
A process model that knows about body mass, contacts and grips instead of treating every joint as an \
independent constant-velocity random walk: per-segment acceleration limits from inertia, a grip \
constraint between a subject and a held object, ground and body-to-body contacts (including in pair \
techniques and rolling falls), with the changing contact state inferred from the data.
"""
categories = ["tracker-core", "ukf-tuning"]
target_release = "TBD"
last_updated = 2026-12-06
```

# Physics-Based Process Model — Status

Feasibility note only, nothing implemented. See
[physics-process-model-feasibility.md](physics-process-model-feasibility.md) for the motivation,
the stages, the contact problem and a recommended order.
