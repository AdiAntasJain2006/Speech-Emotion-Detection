# Project Progress

This file records the repository work completed so far and the instructions given by the project owner.
It is updated as work progresses so Git history and project decisions remain easier to review.

## Current Status

- Current phase: Phase 2 (speaker-independent ML evaluation) completed.
- Next planned work: wait for project-owner review before FastAPI and Streamlit work.
- Supported emotions remain Neutral, Happy, Sad, and Angry.
- Repository remote: `AdiAntasJain2006/Speech-Emotion-Detection`

## Instruction Log

### 2026-12-19

1. User requested activation and follow-up of the repository upgrade skill and `AGENTS.md`.
2. Repository audit was performed: existing notebook/script/API structure, dataset, features, and
   evaluation approach were inspected.
3. Major problems were identified, including random recording-level splitting, tuning on all data,
   ordinary/random CV use, test-data reuse, duplicate feature extraction, and an unsupported README
   72% claim.
4. User asked for a Git maintenance rule to be added to `AGENTS.md`.
5. Git maintenance guidance was added and pushed.
6. User requested the project to maintain GitHub progress after every completed phase and asked for
   separate, human-readable commits.
7. Phase 1 was committed and pushed as `6b3cd0d`.
8. User requested a `progress.md` file that preserves the full history of instructions and work.
9. User asked whether to move to or complete Phase 2 and whether to increase emotion classes.
10. Decision: keep four classes for the current evaluation. Neutral has only 96 recordings compared
    with 192 for Happy, Sad, and Angry, so adding classes now is not clearly beneficial and could
    make a limited-data evaluation less reliable.
11. README methodology and actual Phase 2 results were updated.
12. User asked for this instruction history to be maintained in `progress.md` after each instruction.
    This file was created and will continue to be updated with later instructions and work.
13. README and progress documentation were updated for the Phase 2 review.
14. User confirmed that project progress should be maintained with every instruction.
    `progress.md` was created and this entry records the related Git activity.
15. Phase 2 documentation was verified and committed; the commit is listed in Git History below.

## Phase 1 and Phase 2 Work

### Audit

- Inspected the README, notebook-derived Python files, dataset, RAVDESS filenames, FastAPI app,
  requirements, and existing artifacts.
- Confirmed 24 actors and 1,440 `.wav` files.
- Confirmed 672 recordings for Neutral, Happy, Sad, and Angry.
- Confirmed emotion-code counts: Neutral 96; Happy 192; Sad 192; Angry 192.
- Restored the original tracked notebook after it was deleted in the worktree.

### Implemented

- Added shared dataset/actor discovery and actor-based splitting.
- Added reusable, finite 201-value feature extraction.
- Added grouped SVM tuning using training actors only.
- Added held-out metric and confusion-matrix calculation.
- Saved the fitted pipeline and evaluation JSON.
- Added focused dataset, actor-split, feature-dimension, and finite-value tests.

### Phase 2 Methodology

- Training/tuning: actors 01-20, 560 recordings.
- Final test: actors 21-24, 112 recordings.
- Cross-validation: five-fold `StratifiedGroupKFold` on training actors.
- Hyperparameter search: 12 randomized configurations optimizing macro F1.
- Final test actors: used once after model selection.
- Pipeline: `SelectKBest` -> `StandardScaler` -> `SVC`.

### Actual Phase 2 Results

- Grouped-CV macro F1: 0.6242
- Held-out accuracy: 0.6250
- Held-out macro precision: 0.5630
- Held-out macro recall: 0.5703
- Held-out macro F1: 0.5563
- Selected model: RBF SVM, `C=10`, `gamma=0.001`, balanced class weights,
  `SelectKBest(k=120)`.

Per-class held-out F1:

- Angry: 0.8052
- Happy: 0.5763
- Neutral: 0.2308
- Sad: 0.6129

## Git History

- `066c191` Readme file for Speech Emotion Detection project
- `6b3cd0d` Fix speaker-independent model evaluation
- `5516dac` Document Git and GitHub maintenance
- `6c3bc91` Document the Phase 2 evaluation

Additional commits will be added here as completed, verified phases are pushed.

## Important Decisions

- Keep Neutral, Happy, Sad, and Angry for the current implementation.
- Do not silently change emotion classes.
- Keep final test actors completely unseen during tuning.
- Keep SVM decision scores distinct from probabilities; no probability claims are made.
- Do not start FastAPI or Streamlit until the project owner reviews the Phase 2 result.
