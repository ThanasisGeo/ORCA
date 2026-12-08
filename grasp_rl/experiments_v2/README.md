# Πειράματα training v2

Δοκίμασα 6 παραλλαγές του training (A–F), με 3 seeds την καθεμία. Όλες αξιολογήθηκαν με τον ίδιο τρόπο:
100 επεισόδια με τυχαίους κύβους (20–150 g, τριβή 0.5–1.2). Μετράω πόσο συχνά ο κύβος δεν έπεσε και
κουνήθηκε λιγότερο από 3 cm ή από 1 cm αφού έφυγε το τραπέζι.

| | config (`configs/`) | αλλαγή |
|---|---|---|
| A | `residual_cube_grip.yaml` | καμία, το config που ήδη υπήρχε (ανοχή 3 cm) |
| B | `residual_cube_grip_tol1cm.yaml` | ανοχή 1 cm αντί για 3 cm |
| C | `residual_cube_grip_tol1cm_stack3.yaml` | B + η policy βλέπει τις 3 τελευταίες παρατηρήσεις |
| D | `residual_cube_grip_tol1cm_grip3x.yaml` | B + 3 φορές μεγαλύτερη ποινή σφιξίματος |
| E | `residual_cube_grip_tol1cm_stack3_gripcurr.yaml` | C + η ποινή του D, αλλά σταδιακά, 6M βήματα |
| F | `residual_cube_grip_tolcurr_stack3_gripcurr.yaml` | E + ανοχή που μικραίνει σταδιακά (3 → 2 → 1 cm) |

**Ανοχή:** πόσο επιτρέπεται να κουνηθεί ο κύβος για να θεωρείται ότι το χέρι τον κρατάει.

Αποτελέσματα: [`RESULTS.md`](RESULTS.md). Τι κατάλαβα από αυτά: [`CONCLUSIONS.md`](CONCLUSIONS.md).

## Διαγράμματα (`figures/`)

Είναι καινούρια διαγράμματα. Συγκρίνουν τα πειράματα μεταξύ τους, κάτι που δεν έκανε κανένα από τα
διαγράμματα που υπήρχαν ήδη στο repo.

- `1_success.png`: πόσο συχνά κράτησε τον κύβο κάθε πείραμα, στα 3 cm και στο 1 cm.
- `2_by_mass.png`: το ίδιο στο 1 cm, χωρισμένο ανά βάρος κύβου.
- `3_grip_vs_success.png`: επιτυχία στο 1 cm σε σχέση με το πόσο δυνατά σφίγγει το χέρι.
- `4_training.png`: πώς ανεβαίνει η επιτυχία κατά τη διάρκεια του training, μία γραμμή ανά seed.

Τα διαγράμματα του `diagnose.py`, που υπήρχαν ήδη στο repo, βρίσκονται μέσα σε κάθε run
(`runs/<run>/diagnose_final_model/`). Δείχνουν ένα run κάθε φορά.

## Βίντεο (`media/`)

- `E.mp4`: το καλύτερο μοντέλο (E, seed 0) σε 4 κύβους: 30 g, 80 g, 140 g, και 140 g γλιστερό.
- `others.mp4`: χωρίς RL, A, B, C, D και F, στους ίδιους 4 κύβους, δίπλα-δίπλα.

## Εντολές

Από τον φάκελο `grasp_rl/`, με ενεργό το `.venv` του ORCA:

```bash
# βίντεο
MUJOCO_GL=egl python experiments_v2/record_video.py --runs runs/*_v2_E_s0 --out experiments_v2/media/E.mp4
MUJOCO_GL=egl python experiments_v2/record_video.py --cols 3 --out experiments_v2/media/others.mp4 \
    --runs scripted runs/*_v2_A_s0 runs/*_v2_B_s0 runs/*_v2_C_s0 runs/*_v2_D_s0 runs/*_v2_F_s0
# άλλοι κύβοι (μάζα σε kg:τριβή), μισή ταχύτητα
MUJOCO_GL=egl python experiments_v2/record_video.py --runs runs/*_v2_E_s1 --cases 0.05:1.0 0.12:0.6 \
    --fps 25 --out experiments_v2/media/E_s1.mp4

python experiments_v2/eval_run.py runs/<run>   # αξιολόγηση ενός run -> runs/<run>/eval_v2/
python experiments_v2/summarize.py             # ξαναφτιάχνει RESULTS.md και figures/

bash experiments_v2/run_all.sh                 # ξανατρέχει A–D (~30 λεπτά ανά run)
bash experiments_v2/run_E.sh                   # E (~45 λεπτά ανά run)
bash experiments_v2/run_F.sh                   # F
```

Τα `run_*.sh` εκπαιδεύουν, αξιολογούν και τρέχουν το `diagnose.py` για κάθε run, ένα-ένα. Αν
σταματήσουν, ξεκινούν ξανά από εκεί που έμειναν. Χρησιμοποιούν 8 envs αντί για 16, γιατί κάθε env
θέλει ~0.7 GB μνήμη και με 16 τελείωνε η μνήμη (13 GB).
