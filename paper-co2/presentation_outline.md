# Presentation Outline — Fleet Intelligence and HEMM Operations

**Title:** Fleet Intelligence and HEMM Operations: Learning and Design Intelligence Perspective

**Arc:** Motivation -> Data -> ETA Prediction -> Dispatch Policy
Each section opens with one guiding question that the slides then answer.

---

## 0. Title
**Slide text:**
- Fleet Intelligence and HEMM Operations: Learning and Design Intelligence Perspective
- [Your Name]
- Supervisor: [Supervisor Name]
- [Department / Institute]
- [Date]

*No data or figures.*

---

## 0b. Outline
**Slide text:**
- Motivation — why intelligent dispatch matters
- Data — how we generate and structure haulage data
- ETA Prediction — learning travel time from that data
- Dispatch Policy — turning prediction into decisions
- Results — learned policies vs hand-coded rules
- Conclusion — what we learned about designing dispatch

*No data or figures.*

---

## 1. Motivation
**Guiding question:** *Why do haul trucks need intelligent dispatch in the first place?*

- Surface mining moves material with fleets of heavy earth-moving machinery (HEMM).
- Productivity depends entirely on dispatch: which truck goes to which loader or dump, and when.
- Hand-coded rules (round-robin, FIFO, nearest) are what operations use today.
- As haulage turns autonomous, dispatch becomes a learning and design problem.
- Goal: can we design a policy that beats the simple rules used in practice?

---

## 2. Data
**Guiding question:** *Where does the data come from, and what does it give us?*

- An instrumented physics-based haulage simulator is used as a data source.
- Per-second telemetry and lifecycle events are logged.
- These are merged into a trip-level dataset of haulage cycles.
- The dataset is the foundation for both the prediction and dispatch stages.

**Scale (three tiers):**
- Real instrumented haulage cycles from the simulator (ground truth).
- Synthetic trips fitted to per-route medians of the real trips: a fast
  surrogate that stays close to real behaviour.
- Large-scale RL training trips drawn from the surrogate.

*Numbers kept qualitative on this slide; exact counts can go in a footnote/backup.*

---

## 3. ETA Prediction
**Guiding question:** *With this data in hand, what can we learn from it?*

- We study ETA (expected travel time) prediction for haulage cycles.
- Prediction is a stepping stone: to decide well, you must first anticipate outcomes.
- Progression of models, from simple to structured:
  - Classical regressors — linear, tree-based.
  - Graph-based models over the mine road graph — capture route structure.
- Takeaway: the learned ETA captures cycle-time structure that static rules cannot.

*Text-only slide; an ETA model comparison figure is optional if available.*

---

## 4. Dispatch Policy
**Guiding question:** *How do we turn prediction into a decision policy?*

- We design dispatch on top of the learned ETA.
- Four reinforcement-learning architectures: per-truck, one-for-all (central),
  per-mine bidding, and universal mine-dump policies.
- Compared against six hand-coded heuristics (round-robin, FIFO, load-balance, ...).
- Fairness contract: same environment, same reward, same evaluation suite.

---

## 5. Results
**Guiding question:** *Does learning actually beat the hand-coded rules?*

- All four learned policies reduce mean trip duration versus the naive
  round-robin baseline (399.6 s) by 28.9% to 33.1%.
- Winner: the per-mine bidding architecture reaches 267.4 s, a 33.1% cycle-time
  reduction.

---

## 6. Conclusion
**Guiding question:** *What have we learned about designing dispatch?*

- We built an end-to-end pipeline: data generation -> ETA prediction -> dispatch design.
- Learned, ETA-aware dispatch delivers strong fleet performance from realistic
  operational data alone.
- Design lesson: on this problem, the information structure matters more than
  the agent framing.
- Future work: multi-objective dispatch (fuel, balance, queue externalities) and
  scaling to larger fleets.

*Text-only slide; optional summary figure.*

---

## 7. Thank You / Q&A
**Slide text:**
- Thank you.
- Questions?
- Contact: [email]

*No data or figures.*

---

## Backup (for Q&A, not presented)
- Fairness contract details
- Full baseline ladder
- Limitations and threats to validity
- Additional training curves

---

## Suggested visuals (from Simulation/analysis/rl/graphs/)
- `1_reward_bar.png` — final reward all methods
- `2_radar_profile.png` — metric profiles vs baseline
- `4_metric_heatmap.png` — scorecard across methods and metrics
- `5_seed_spread.png` — seed-to-seed stability
- `6_vs_eta_min.png` — RL vs baseline comparison
