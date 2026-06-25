# Tasks: 鍩轰簬 DINOv2 鐨勯仴鎰熷彉鍖栨娴嬩笌鍙鍖栫郴缁?
**Input**: Design documents from `/specs/001-dinov2-change-detection/`  
**Prerequisites**: plan.md, spec.md, research.md, data-model.md, contracts/api.yaml, quickstart.md  
**Tests**: TDD was not explicitly requested. Tasks include implementation and validation steps needed for acceptance.

**Organization**: Tasks are grouped by user story to enable independent implementation and testing of each story.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel because it touches different files and has no dependency on incomplete tasks
- **[Story]**: User story mapping from spec.md
- All descriptions include exact file paths

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: Initialize backend/frontend skeleton, dependency manifests, and default configuration files.

- [X] T001 Create backend package directories and `__init__.py` files under `backend/src/change_detection/`, `backend/src/api/`, and `backend/src/cli/`
- [X] T002 Create frontend Vite React structure in `frontend/package.json`, `frontend/index.html`, and `frontend/src/`
- [X] T003 Create backend dependency manifest in `backend/requirements.txt`
- [X] T004 [P] Create default training configuration in `backend/configs/train.yaml`
- [X] T005 [P] Create default inference configuration in `backend/configs/infer.yaml`
- [X] T006 [P] Create project ignore rules for generated datasets, checkpoints, logs, and frontend dependencies in `.gitignore`

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Core infrastructure that must exist before any user story can be implemented.

**CRITICAL**: No user story work can begin until this phase is complete.

- [X] T007 Implement configuration loading and device selection helpers in `backend/src/change_detection/config.py`
- [X] T008 [P] Implement paired filename discovery and skipped-pair reporting in `backend/src/change_detection/data/pairing.py`
- [X] T009 [P] Define shared data schemas for API and job records in `backend/src/api/schemas.py`
- [X] T010 Define the model interface base classes in `backend/src/change_detection/models/base.py`
- [X] T011 Implement model registry registration, lookup, and checkpoint metadata handling in `backend/src/change_detection/models/registry.py`
- [X] T012 Implement metric calculation utilities for IoU, F1, precision, recall, and accuracy in `backend/src/change_detection/engine/metrics.py`
- [X] T013 Implement JSON/JSONL inference record writers in `backend/src/change_detection/jobs/records.py`
- [X] T014 Implement in-memory job store and progress state transitions in `backend/src/change_detection/jobs/store.py`
- [X] T015 Create FastAPI application factory and health endpoint in `backend/src/api/app.py`

**Checkpoint**: Foundation ready; user story implementation can proceed.

---

## Phase 3: User Story 1 - 璁粌骞惰瘎浼板彉鍖栨娴嬫ā鍨?(Priority: P1) MVP

**Goal**: Train, validate, test, save, and report a DINOv2-based pixel-level change detection model.

**Independent Test**: Run `python backend/src/cli/train.py --config backend/configs/train.yaml` on a small paired dataset and verify best model, final model, log, and metrics files are produced.

### Implementation for User Story 1

- [X] T016 [P] [US1] Implement paired change detection dataset loading and preprocessing in `backend/src/change_detection/data/dataset.py`
- [X] T017 [US1] Implement DINOv2 Siamese model with shared pre/post backbone weights and change head in `backend/src/change_detection/models/dinov2_siamese.py`
- [X] T018 [US1] Register the `dinov2_siamese` model factory in `backend/src/change_detection/models/registry.py`
- [X] T019 [US1] Implement training loop with validation, mixed precision option, checkpoint saving, and logging in `backend/src/change_detection/engine/trainer.py`
- [X] T020 [US1] Implement test/evaluation pass and metric export in `backend/src/change_detection/engine/trainer.py`
- [X] T021 [US1] Implement CLI argument parsing and training entrypoint in `backend/src/cli/train.py`
- [X] T022 [US1] Add best-model and final-model output paths to `backend/configs/train.yaml`
- [X] T023 [US1] Document the training command and expected artifacts in `specs/001-dinov2-change-detection/quickstart.md`

**Checkpoint**: US1 is functional when training produces checkpoints, logs, and metrics.

---

## Phase 4: User Story 2 - 鎵ц鐩綍绾ф壒閲忓彉鍖栨娴?(Priority: P2)

**Goal**: Use a selected model to process paired directories and save masks, contour overlays, and inference records.

**Independent Test**: Run `python backend/src/cli/batch_predict.py --config backend/configs/infer.yaml` on directories with multiple same-name pairs and verify outputs for every valid pair plus records for skipped files.

### Implementation for User Story 2

- [X] T024 [US2] Implement checkpoint loading and unified prediction flow in `backend/src/change_detection/engine/predictor.py`
- [X] T025 [US2] Implement image preprocessing, tiled or resized inference handling, and mask postprocessing in `backend/src/change_detection/engine/predictor.py`
- [X] T026 [P] [US2] Implement contour extraction from binary masks in `backend/src/change_detection/visualization/contours.py`
- [X] T027 [US2] Implement transparent-interior contour overlay saving in `backend/src/change_detection/visualization/overlays.py`
- [X] T028 [US2] Implement batch prediction orchestration with same-name matching and recoverable per-file errors in `backend/src/change_detection/engine/predictor.py`
- [X] T029 [US2] Save masks, overlays, aggregate job records, and per-item statuses under the configured output directory in `backend/src/change_detection/engine/predictor.py`
- [X] T030 [US2] Implement CLI argument parsing and batch prediction entrypoint in `backend/src/cli/batch_predict.py`
- [X] T031 [US2] Add model path, input directories, output directory, threshold, contour style, and device options to `backend/configs/infer.yaml`
- [X] T032 [US2] Update quickstart batch inference acceptance checks in `specs/001-dinov2-change-detection/quickstart.md`

**Checkpoint**: US2 is functional when directory prediction saves masks, contour overlays, and records.

---

## Phase 5: User Story 3 - 閫氳繃 Web 娴忚棰勬祴缁撴灉 (Priority: P3)

**Goal**: Provide a browser workflow for selecting a model, entering directories, launching batch prediction, tracking progress, and browsing results.

**Independent Test**: Start backend and frontend, choose a model and directories, launch prediction, observe progress, and navigate results with previous/next controls.

### Implementation for User Story 3

- [X] T033 [P] [US3] Implement model listing and custom model validation routes in `backend/src/api/routes_models.py`
- [X] T034 [US3] Implement batch prediction start, job status, and result listing routes in `backend/src/api/routes_predict.py`
- [X] T035 [US3] Mount prediction routes and static result file access in `backend/src/api/app.py`
- [X] T036 [P] [US3] Implement frontend API client for models, jobs, and results in `frontend/src/api.ts`
- [X] T037 [P] [US3] Implement model selection and custom model path UI in `frontend/src/components/ModelSelector.tsx`
- [X] T038 [P] [US3] Implement directory path form for pre image directory, post image directory, and output directory in `frontend/src/components/PathForm.tsx`
- [X] T039 [P] [US3] Implement progress display component in `frontend/src/components/ProgressBar.tsx`
- [X] T040 [P] [US3] Implement three-panel result browser with previous/next controls in `frontend/src/components/ResultViewer.tsx`
- [X] T041 [US3] Integrate model selection, path form, prediction start, progress polling, and result browsing in `frontend/src/App.tsx`
- [X] T042 [US3] Style the Web UI for side-by-side pre image, contour result, and post image viewing in `frontend/src/styles.css`
- [X] T043 [US3] Update `specs/001-dinov2-change-detection/quickstart.md` with backend and frontend run commands

**Checkpoint**: US3 is functional when a browser user can run and browse a batch prediction.

---

## Phase 6: User Story 4 - 浠ラ€忔槑杞粨淇濈暀鍦扮墿缁嗚妭 (Priority: P4)

**Goal**: Enforce contour-only visualization throughout CLI and Web outputs so changed areas are visible without hiding source imagery.

**Independent Test**: Generate an overlay from a mask with a known changed area and visually confirm only the boundary is drawn while the interior remains transparent.

### Implementation for User Story 4

- [X] T044 [US4] Add validation that overlay generation never writes filled-mask pixels in `backend/src/change_detection/visualization/overlays.py`
- [X] T045 [US4] Add contour color, thickness, and threshold controls to `backend/configs/infer.yaml`
- [X] T046 [US4] Expose contour visualization settings in API schemas in `backend/src/api/schemas.py`
- [X] T047 [US4] Show contour overlay as the middle panel source in `frontend/src/components/ResultViewer.tsx`
- [X] T048 [US4] Document contour-only visualization behavior in `specs/001-dinov2-change-detection/quickstart.md`

**Checkpoint**: US4 is functional when every accepted visualization output uses transparent contour lines only.

---

## Final Phase: Polish & Cross-Cutting Concerns

**Purpose**: Acceptance validation, extension readiness, and cleanup across all stories.

- [X] T049 [P] Add unit validation for file pairing behavior in `backend/tests/unit/test_pairing.py`
- [X] T050 [P] Add unit validation for model registry behavior in `backend/tests/unit/test_registry.py`
- [X] T051 [P] Add unit validation for contour extraction and transparent overlay behavior in `backend/tests/unit/test_visualization.py`
- [X] T052 [P] Add API contract validation for model and prediction endpoints in `backend/tests/contract/test_api_contract.py`
- [X] T053 Add integration validation for CLI batch prediction on a tiny fixture dataset in `backend/tests/integration/test_batch_predict.py`
- [X] T054 Add frontend smoke validation for model selection, progress, and result browser components in `frontend/tests/app.smoke.test.tsx`
- [X] T055 Verify `specs/001-dinov2-change-detection/contracts/api.yaml` matches implemented FastAPI routes
- [ ] T056 Run the full quickstart workflow and record any deviations in `specs/001-dinov2-change-detection/quickstart.md`
- [X] T057 Review generated files for hard-coded local paths and move defaults into `backend/configs/train.yaml` or `backend/configs/infer.yaml`
- [X] T058 Add extension notes for ChangeFormer, BIT, SNUNet, and TinyCD adapters in `backend/src/change_detection/models/registry.py`

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: No dependencies
- **Foundational (Phase 2)**: Depends on Setup completion and blocks all user stories
- **US1 Training (Phase 3)**: Depends on Foundational
- **US2 Batch Inference (Phase 4)**: Depends on Foundational and can use any compatible checkpoint, but benefits from US1 output
- **US3 Web System (Phase 5)**: Depends on Foundational and US2 prediction services
- **US4 Contour Visualization (Phase 6)**: Depends on US2 visualization outputs and integrates with US3 result browsing
- **Polish**: Depends on all desired user stories being complete

### User Story Dependencies

- **User Story 1 (P1)**: Starts after Foundational; no dependency on other stories
- **User Story 2 (P2)**: Starts after Foundational; can be developed with a fixture checkpoint before US1 training is complete
- **User Story 3 (P3)**: Depends on US2 API/service behavior for launching and browsing predictions
- **User Story 4 (P4)**: Depends on US2 overlay generation and US3 result display

### Within Each User Story

- Data/model interfaces before training or prediction services
- Prediction services before API routes
- API client before frontend integration
- Contour extraction before overlay saving
- Core implementation before acceptance validation

### Parallel Opportunities

- T004, T005, and T006 can run in parallel after T001-T003 are started
- T008, T009, T012, T013, and T014 can run in parallel after T007
- T016 can run while T017 is implemented, then both feed T019
- T026 can run while T024-T025 are implemented
- T033 and T036-T040 can run in parallel once API schemas are stable
- T049-T052 can run in parallel during final validation

---

## Parallel Example: User Story 3

```text
Task: "Implement model listing and custom model validation routes in backend/src/api/routes_models.py"
Task: "Implement frontend API client for models, jobs, and results in frontend/src/api.ts"
Task: "Implement model selection and custom model path UI in frontend/src/components/ModelSelector.tsx"
Task: "Implement directory path form for pre image directory, post image directory, and output directory in frontend/src/components/PathForm.tsx"
Task: "Implement progress display component in frontend/src/components/ProgressBar.tsx"
Task: "Implement three-panel result browser with previous/next controls in frontend/src/components/ResultViewer.tsx"
```

---

## Implementation Strategy

### MVP First (User Story 1 Only)

1. Complete Phase 1 setup.
2. Complete Phase 2 foundation.
3. Complete Phase 3 training and evaluation.
4. Validate that training produces checkpoints, logs, and metrics.

### Incremental Delivery

1. Deliver US1 training pipeline.
2. Add US2 CLI batch inference and saved artifacts.
3. Add US3 browser workflow on top of the batch service.
4. Add US4 contour-only enforcement and visualization polish.
5. Complete final validation and extension-readiness work.

### Parallel Team Strategy

After Phase 2, one developer can implement model training, another can implement prediction/visualization services, and a frontend developer can build UI components against the API contract. Integration should occur at the checkpoints listed above.

## Notes

- [P] tasks touch separate files or are otherwise independent.
- [US1], [US2], [US3], and [US4] labels map directly to spec user stories.
- Generated masks are artifacts, but accepted overlays must be contour-only with transparent interiors.
- Future model integrations should add registry adapters without changing Web result browsing or batch orchestration.

