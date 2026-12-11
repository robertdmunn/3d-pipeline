# Phase 3 — per-digit curl metrics in motion_contracts (2026-12-08)

Proposal Phase 3 ("close the loop") asks for a **per-digit curl clamp** as
an fcurve post-process, "clamp index/middle/ring/pinky curl to mesh-consistent
limits measured from the skinning response (start at 20-25 deg; refine per asset
from the hand_qa + stretch data) — bounds worst-case tears on borderline
meshes without freezing. Record the clamp in motion_contracts as curl_max."

This pass implements the measurement half (contract-side `curl_max_<side>_<digit>`
for Thumb/Index/Middle/Ring/Pinky on the pose-bone heads of the Mixamo /
legacy finger chains) and does NOT change any bake behaviour. The clamp itself
is still deferred until a golden asset exists and the metrics have been read
against that asset's hand-gate/finger_audit output.

## What shipped

- scripts/motion_contracts.py: per-digit chain flexion summed over the digit
  (consecutive segment pairs from the 4-phalanx chain), recorded per clip as
  curl_max_L_Thumb, curl_max_L_Index, curl_max_L_Middle, curl_max_L_Ring,
  curl_max_L_Pinky, plus the R_ set — 10 new informational metrics per clip.
- _HUMAN_FINDING_BONES maps them to the digit chains (viewer/finding plumbing).
- No RULES entries; knee_delta lesson stands: uncalibrated thresholds do not
  ship. Golden-asset calibration comes first.
- Verified on the intact template skip build (published baked artifact
  assets/rigged/pixal3d_00016-template-skip-bake.glb): metrics emit on
  Idle/Walk/Run — Idle finger flex injected 0-5 deg, Run ~4-13 deg, Walk
  ~8.6-10.5 deg summed flexion injection; Thumb curl_max ranges from ~1.7
  (rigid backhand) to ~9 (Run) — informational only. hand_p99 max 1.479
  (Walk) on the hand gate; tear15_frac max 0.01 (Walk) — thresholds at
  the 1.6/0.01 limit, no rule triggered; Idle/Run well under.
  curl_max reflects the heaviest flexion across the whole chain, not per
  joint.

Known measurement property: summed flexion across the chain is monotone in
phalanx bend but not equal to any joint's absolute angle; contracts want a
mesh-consistent "curl budget" per digit, so sum-to-max is the honest statistic.

## Honest limits

- Values on 00016-template-bake2 come from the tpose-collapsed intermediate
  build (see docs/phase2-unirig-2026-12-07.md). Numbers are informational,
  not calibration targets.
- No bake clamp applied; no clip is re-frozen; nothing downstream consumes
  these keys yet.
- Legacy 3-phalanx rigs (LeftIndex1..3) are handled by the same code path;
  4-chain Mixamo rigs produce the cleanest numbers.
- Thumb chain measured with the same machinery despite its anatomy not being
  a parallel flexion chain — its curl_max is not comparable to the finger
  values for tonnage accounting; calibration per digit is mandatory.

## Next calibration step (phase-4)

Once a golden asset passes hand_gate (or is released at 1.6 with freeze-fingers):
read curl_max_* across all 8 clips per golden asset, set the bake clamp to
  clamp_p99 + margin, and promote curl_max_* to RULES with warn/fail severities.
Track with motion_contracts (already in `RULES`).
