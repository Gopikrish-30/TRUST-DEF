# Threat Model and Evaluation Assumptions

TRUST-DEF is a **defensive, offline** research study on public benchmark data. This
document states precisely what is in scope, what is explicitly out of scope, and
the caveats that bound every claim.

---

## 1. In scope

1. **Distribution shift** — evaluation features differ statistically from the
   training/reference features. Measured with PSI and Jensen–Shannon divergence.
2. **Unknown attack category** — one or more attack families (`dos`, `injection`)
   are excluded entirely from training, calibration, and validation, then used only
   in the dedicated unknown-attack evaluation.
3. **Controlled feature perturbation** (Phase 8) — selected numeric features are
   altered within explicitly defined, per-feature bounds to test sensitivity.
4. **Missing / corrupted features** (Phase 8) — controlled missingness/corruption
   on a specified feature subset.

---

## 2. Out of scope (unless separately justified)

- Detecting every real-world zero-day.
- Protection against all adaptive attackers.
- Packet-level or physical-network security claims from flow-level experiments.
- Generalisation to operational defence networks from public benchmarks alone.
- Cryptographic integrity of network sensors from a model score.

---

## 3. Adversarial-evaluation caveat

A tabular NetFlow vector is **not** a packet trace. Arbitrarily perturbing a
feature can produce an impossible or internally inconsistent flow (e.g. packet
counts inconsistent with byte totals). Therefore the robustness phase will:

- define perturbations per feature with justified bounds;
- preserve inter-feature constraints where possible;
- clearly label tests as **synthetic sensitivity analyses**, not realistic attacks;
- report feature-validity limitations rather than overstating attacker capability.

---

## 4. Statistical-interpretation caveats

- **Covariate shift ≠ concept drift.** Our drift module detects changes in the
  feature distribution. Without delayed labels it cannot prove the feature→label
  relationship changed. Output is labelled accordingly.
- **Unknown-benchmark-class ≠ zero-day.** A held-out benchmark attack is a useful
  proxy, not evidence of real zero-day detection.
- **Calibration can degrade under shift.** Temperature fitted on in-distribution
  calibration data may not hold on shifted evaluation data; this is measured, not
  assumed away.

---

## 5. Forensic-record caveat

The evidence log uses an optional SHA-256 hash chain. A verified, protected chain
makes **post-hoc alteration of stored records detectable**. It does **not**:

- authenticate the original sensor or input;
- guarantee completeness of capture;
- by itself establish a legal chain of custody.

Sensitive raw traffic is not stored unnecessarily.

---

## 6. Operational-response caveat

The decision policy (`ACCEPT` / `DEFER` 2-way selective gate) is evaluated **offline as a policy
simulation**. A predicted attack does not trigger any real network action. No part
of this project connects to, scans, or modifies live infrastructure.
