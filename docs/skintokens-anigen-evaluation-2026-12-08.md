# SkinTokens / AniGen evaluation — Phase-3 evidence pass (2026-12-08)

Evaluation-only. No weights downloaded, no code integrated. Both projects are
from VAST-AI-Research and surfaced by the rigging-accuracy proposal's Phase-3
amendment ("Evaluate SkinTokens / AniGen-on-the-CUDA-box as evidence arrives").

Repo tracking state and license findings below; sizes from HF API siblings;
no runtime measurements (this host has no NVIDIA GPU — CUDA spike is out of
scope here; the ROCm box is ROCm, the CUDA box (RTX 3060)-12GB is the only candidate).

## SkinTokens (arXiv:2602.04805, TokenRig)

- Repos: https://github.com/VAST-AI-Research/SkinTokens (code) and
  https://huggingface.co/VAST-AI/SkinTokens (weights). License **MIT** (code
  and weights published under MIT — consistent with the GGUF mirror
  provenance notes; treat as MIT pending THIRD-PARTY review against their
  repo). arXiv preprint, 2026.
- What it is: learned **discrete** representation of sparse vertex skinning
  weights (FSQ-CVAE, 64,000 entries); TokenRig (GRPO-trained autoregressive
  rig model) generates **skeleton + weights as one token sequence**.
  `demo.py --input giraffe.glb --output out.glb --use_transfer` is the
  inference path; `skin_vae_2_10_32768/last.ckpt` (tokenizer) +
  `articulation_xl_quantization_256_token_4/grpo_1400.ckpt` (generator) on
  HF, both downloadable (verified 302→CDN, 200 OK). No training calls in
  scope — weights are the product.
- What it replaces (in principle): our template weight transfer
  (`scripts/template_conform_mixamo.py`) and nearest-vertex weight fold —
  a learned mapping from joint layout to weights instead of NN matching.
- Fit for this pipeline: highest-relevance of the two for Phase 3/4 —
  it directly attacks the same failure domain (learned weights on a rigged
  skeleton) where our hand columns are blocked today (UNIG bones' ~zero-
  thumb masses on 00016, finger_audit PADDLE gate).
- Risks / unknowns:
  - Humanoid anatomy unmeasured in their examples (giraffe demo; Bone_vertex
    conditioning unknown; hand/digit articulation not yet showed in public
    evidence).
  - 64k-entry codebook — placement artifacts on sculpts with non-humanoid
    topology (sails, wearable props) unmeasured.
  - Requires PyTorch + CUDA; no ROCm story measured. the CUDA box (RTX 3060) (12GB)
    borderline for GRPO-sized checkpoints + 400k-vertex meshes.
  - Their benchmarks (2.89X on "ModelsResource"/"Articulation 2.0" columns)
    are vendor-reported, not pose-normalized to our GT tranche; any verdict
    must re-run our GT/hand-gate before adopting.
  - Two weights to fetch: FSQ-CVAE `last.ckpt` and TokenRig `grpo_1400.ckpt`.
    Sizes via HF API don't give sizes; budget ~1–2 GB total (not verified).
- Decision gate (Phase 4 candidate): a bounded the CUDA box session (off-peak,
  ≤ 30 GB VRAM cache, single GPU, CUDA), 1 asset (00016 cleaned), vs the
  phase-1/2 GT + finger_audit arbiters. If hand-gate p99 ≥ 1.6 on 00016 AND
  finger_audit ≥ RESOLVABLE AND pose-normalized GT hand accuracy ≥ UniRig
  A/B, adopt for the learned-skin track; else keep template nearest-4
  weights as-is.

## AniGen (arXiv:2604.08746, SIGGRAPH 2026)

- Repo: https://github.com/VAST-AI-Research/AniGen (MIT); weights on HF:
  https://huggingface.co/VAST-AI/AniGen under `AniGen_Weights`.
- What it is: image → **animatable 3D asset** (shape + skeleton + weights)
  via Unified S³ Fields. End-to-end generation stage, not a rigging tool per
  se. Replaces the **stage-1/2 generator class** (Trellis-2/Pixal3D) with a
  rig-native generator.
- License finding: source code MIT; `extensions/CUBVH/` (training BVH only)
  is non-commercial/research (instant-ngp derivative) and is NOT required for
  inference. So: inference-only use is MIT-clean; training use is not.
- Fit for this pipeline: wrong slot for Phase 3. It competes with stage-2
  output, not with rigging/weight transfer. Adopting it would be an
  architecture-level decision (new generator → downstream rig/bake/hand-gate
  contracts all change), and it inherits single-view generation limits:
  fused hands remain fused (no rig fixes that — the hand_qa fused_hands
  lesson still applies).
- Risks: staging a full AniGen inference stack on the CUDA box (S³ field deps,
  torch+CUDA+third-parties) is a 1–2 day integration effort; license-for-
  derivatives ship story would need review vs our consumers; topology of
  AniGen output (quadrilemma: quad mesh vs tri) unmeasured; no GT-vs-ours
  evidence for hand quality yet.
- Decision gate: PARK for Phase 4+ — revisit only if Stage-2 generation
  quality becomes the binding constraint AND an off-the-shelf install recipe
  exists. Until then, zero Phase-2/3 budget.

## Comparison matrix

|                       | Slot                        | Code | Weights | GPU     | Fit (this program) |
|-----------------------|-----------------------------|------|---------|---------|--------------------|
| SkinTokens            | stage-3 weights (learned)   | MIT  | MIT, HF | CUDA    | High; next step    |
| AniGen                | stage-2 generator           | MIT  | MIT, HF | CUDA    | Low; park          |
| NeDO (separate doc)   | cloth solver render-track   | Apache-2.0 | Apache-2.0, HF-file | CUDA | Pass — no consumer |

## What remains open

- No runtime spike yet on either project; no GPU budget committed.
- Pose-normalized skinning/rig accuracy vs our GT tranche is unmeasured.
- SkinTokens humanoid topology, hand correctness, and 1.6 bar capability:
  unverified; the GT gate stays the arbiter regardless of vendor numbers.
- AniGen licensing review for shipped assets (even inference-only) if ever
  adopted: derivatives would carry its MIT terms plus third-party notices;
  acceptable internally, needs legal review for public release.

## Recommendation

1. SkinTokens → Phase-4 (learned-skin) candidate: spec a bounded the CUDA box
   spike (1 asset, 00016 cleaned), measure with the phase-1 GT + finger_audit
   + hand-gate arbiters; no commitments to weights/code until those numbers
   exist.
2. AniGen → park; revisit only for the Stage-1/2 generator lane.
3. NeDO → pass (see docs/nedo-evaluation-2026-12-08.md); no cloth consumer
   exists, and the layer is wrong for the current gates.
4. Unchanged: 1.6 gate stays uncalibrated; freeze-fingers default stays;
   hand_qa remains the Stage-1 backstop for fused wells.
