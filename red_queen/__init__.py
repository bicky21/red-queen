"""RED QUEEN AI - Milestone M9.5.

Deterministic simulated recovery with explicit action scoring, affect
experiments (M1-M1.1), persistent and advisory SQLite memory (M2-M2.1),
a bounded goal-directed planner with policy enforcement, replanning and
independent verification (M3), memory-informed planning studies
(M3.2-M3.6), an untrusted text-based proposal interface (M4), and an
opt-in, loopback-only local-model adapter for Ollama (M4.1), and
experimental prompt styles and trusted-feedback retries (M4.2),
and noisy sensors with belief-box agents (M5) that can detect a too-small
noise bound (M5.1), and redundant-sensor fusion against sensor bias (M5.2),
consolidated into one SafeEstimator with operator alerts and safe halt (M5.3),
and a pre-registered, opt-in cross-sensor isolation rule (M5.4), and optional
untrusted disturbance memory for the sensor-limited agent (M6), and a
measured self-model that predicts its own success (M7) and warns an operator
when it expects to fail (M7.1), tested on unseen fault types (M7.2), with an
optional "am I making progress?" feature (M7.3), and a minimal global
workspace with limited capacity and global broadcast (M8), and a harder,
coupled data-centre world with a pre-registered difficulty study (M9), and a
"distance to goal" heuristic learned from experience (M9.2), kept safe under
noisy temperature sensors by an interval belief and worst-case planning (M9.3),
an optional crash-free planning rule (M9.4), and two temperature sensors per
server fused into a sharper belief (M9.5).
Standard library only.
"""

__version__ = "0.29.0"
MILESTONE = "M9.5"
