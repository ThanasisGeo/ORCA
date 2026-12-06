# Overnight run, 2026-12-06: morning summary

Written for Michalis. Details: RESULTS.md R8–R12, DECISIONS.md D16–D17. Every result is
committed (last commit at the end of this file). `orca_sim` is still at the local-only commit
`eee91be` (not pushed).

## Path taken

The 40°/45° coverage runs failed the 90% bar on the approved region: 30.4% and 50.6% (R8.1).
Your amendment then set the closing offset to 0.075 rad and the index limit to 45°. The
34-pose hold test at 0.075 rad showed **0% index-dorsal steps** for every pose starting at or
below the 42.x° facet (R8.4), so 45° stood.

The revised FALLBACK 1A found a region shifted by +7.5 mm in x and y that covers **93.5%** at
45° on fresh placements (R8.3). The scripted pinch scored **84.8%** D6 success on the 500 test
seeds (R9): GO. The residual PPO pilot reached ≥ 90% three times in a row and **stopped at 3M
steps with 96.0%** on the 200 selection seeds (R10.2).

I then ran:
- the Stage B preview (R11);
- the A1 continuation (R10.3; it stopped at 2M, and the A0 checkpoint already handled A1);
- the palm-up cache (R12).

I skipped step 4d (below). Everything finished by 05:47; nothing ran after that.

## Key numbers

| What | Seeds | Result | 95% CI |
|---|---|---|---|
| Coverage, approved region, index ≤ 40° / ≤ 45° (R8.1) | 1,000 placements | 30.4% / 50.6% | 27.6–33.3% / 47.5–53.7% |
| Coverage, **shifted region**, index ≤ 45°, X = 20 (R8.3) | 1,000 fresh placements | **93.5%** | 91.8–94.9% |
| Hold test, 34 poses, 0.075 rad, 50 g / 150 g μ 0.5 (R8.4) | 34 each | 34/34 / 34/34 | 90–100% |
| **Scripted baseline V2, D6 headline (R9)** | **500 test** | **424/500 = 84.8%** | **81.4–87.7%** |
| Scripted V2, static_feasible episodes | 471 test | 87.9% | 84.6–90.5% |
| D3 check: 4 cm/s vs 2 cm/s (R9) | 200 selection | 84.5% vs 83.0%, McNemar p = 0.45 | — |
| **Pilot, best checkpoint (3M), A0 (R10.2, PILOT)** | 200 selection | **192/200 = 96.0%** | 92.3–98.0% |
| Pilot, static_feasible episodes | 190 selection | 190/190 = 100% | 98.0–100% |
| A1 continuation, best checkpoint (R10.3, PILOT) | 200 selection (A1) | 192/200 = 96.0% | 92.3–98.0% |
| Stage B preview, held after a 1 N push, script vs policy (R11) | 200 selection | 96.0% vs **84.0%**, p = 1e-7 | — |
| Stage B preview, held after a 2 N push, script vs policy (R11) | 200 selection | 88.0% vs **56.0%**, p = 6e-15 | — |
| Palm-up cache: poses kept at every mass/μ (R12, PROVISIONAL) | 594 poses | 163/594 | — |

## PROVISIONAL decisions (rule-based; please confirm)

1. **D17, closing offset: fixed 0.075 rad.** It is the smallest offset that held all 10
   poses at 150 g μ 0.5 with r ≥ 1.3 (min r 1.71). Object-scaled would lower the median
   final index angle by only 4.4°, under the 5° bar (R8.2).
2. **D17, index starting-angle limit: 45°.** This follows your amendment 7, and the
   amendment's check passed (R8.4).
3. **D17/D8, region: centre (0.1975, −0.0325) ± 5 mm, yaw 45° ± 10°, hand raise +0 mm.**
   `static_feasible` = a pose exists at the 45° limit.
4. **D17, script variant V2:** pre-pose back-off 0.15 rad. Chosen by the rule (best of 5 on
   selection seeds), but all five were within noise of each other (83.0–84.5%).
5. **D16/D17, 8 workers instead of 12** (D2 memory). A Stage A worker uses 1.3 GB. A
   10-worker start was killed by the memory watchdog at 61 s, because other programs on the
   PC hold about 10 GB.
6. **D14, palm-up cache built as PREP** (approved by you). Output labelled PROVISIONAL.

## Fallbacks triggered

- **FALLBACK 1A** (first rule): 40° and 45° both under 90%. Then amendment 8's revised 1A
  ran. The +5 and +10 mm hand-height sweeps were killed by the memory watchdog and not
  repeated within the 60-minute budget, so **the hand-height effect is not measured**. The
  +0 mm region reached the target anyway.
- No 2A/2B (S = 84.8% ≥ 30%). No 3A (the step-0 policy reproduced the script: 87/100,
  inside the CI). No 3B; no plateau.
- **Step 4d skipped:** the Stage 1b policy has a 17-d action (with the wrist) and a 66-d
  observation. It cannot run in the locked-wrist env without code changes.

## Surprises

- **The residual policy is less robust to pushes than the script (R11).** It learned to grip
  lightly (r ≈ 2.5, inside D6's band; the script grips at r ≈ 8). 1 N and 2 N pushes then
  slide the cube out far more often (84% and 56% held, against 96% and 88%). The D6 force
  band and robustness pull in opposite directions; this matters for defining Stage B.
- **The 40° problem came from the squeeze, not the poses.** At 0.15 rad the index rolls
  +16–17° and the total tip force goes over F_max = 10 N in 8/10 runs. At 0.075 rad it
  rolls about +11° and stays under 10 N. D6's F_max note is corrected (R2's 8.4 N bound was
  wrong).
- **All remaining failures are placements with no pose at all** (8 of 200 selection, 17 of
  500 test): the hand never closes. The residual fixed every other failure on selection
  seeds.
- **The approved D8 centre sits at the edge of the good area.** Shifting it 7.5 mm in x and
  y raised 45° coverage from 50.6% to 93.5%.
- **Pad-mesh contact normals come in ~4.5° facet steps**, so D4a angles change one facet at
  a time (R8).
- The A0 checkpoint already handled A1 cubes (98/100 before any A1 training).

## Process notes

- **Memory:** a first region sweep was killed by the watchdog because I ran small tests
  alongside it (my mistake; it cost about 20 min). After that, nothing ran concurrently, and
  every job's log was checked for kills before moving on. The +5/+10 mm sweeps were killed
  with nothing else running: 7 workers on the wide region need about 2 GB each.
- Test seeds were used **only** for the STEP 2 scripted number (R9). The pilot numbers are
  on selection seeds, and the same seeds drove its stopping rule.

## What I need from you

1. Confirm or change the PROVISIONAL decisions above, especially **the shifted region** (it
   changes D8's approved region for Stage A) and the 8-worker limit.
2. **Stage B:** given R11, should Stage A training include perturbations, or should the D6
   force band be raised, before a robustness test is defined?
3. **No-pose placements** (about 4%): drop them from the region, give the script a fallback
   pose, or keep them as failures?
4. Whether to run the pilot's best checkpoint on the **500 test seeds**, and with more
   training seeds (D9 needs 3 for a final config). Nothing was run on test seeds tonight
   except the scripted baseline.
5. **Memory:** more than 8 workers needs either closing other programs (about 10 GB in use)
   or a lighter model per worker (visual meshes). Your call.
6. The `orca_sim` push (`eee91be`), after you talk to Thanasis.
7. Hand height (+5/+10 mm) is still unmeasured, if you want it.

---
Last commit before this file: `fe9c19a` (R12). Runs finished 05:47; nothing running after that.
