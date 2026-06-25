# Feature Specification: 基于 DINOv2 的遥感变化检测与可视化系统

**Feature Branch**: `001-dinov2-change-detection`  
**Created**: 2026-06-15  
**Status**: Draft  
**Input**: User description: "基于 DINOv2 的遥感变化检测与可视化系统，支持训练、测试、批量推理与 Web 可视化，变化结果以透明轮廓方式展示并保存。"

## User Scenarios & Testing *(mandatory)*

### User Story 1 - 训练并评估变化检测模型 (Priority: P1)

研究人员提供前时相影像、后时相影像和变化标签后，系统能够完成训练、验证、测试、模型保存和指标统计，产出可用于后续推理的最优模型和最终模型。

**Why this priority**: 没有可用模型就无法完成变化掩膜生成、批量推理或 Web 展示，是系统 MVP 的核心能力。

**Independent Test**: 使用一个小型遥感变化检测样例数据集执行一次完整训练流程，验证生成训练日志、最优模型、最终模型和测试指标。

**Acceptance Scenarios**:

1. **Given** 配置中指定了训练、验证、测试数据和输出目录，**When** 用户启动训练，**Then** 系统完成训练并保存最优模型、最终模型、训练日志和测试指标。
2. **Given** 前后时相影像存在光照、季节、天气或视角差异，**When** 模型进行训练和验证，**Then** 训练流程应使用鲁棒视觉特征学习真实变化区域，减少伪变化影响。
3. **Given** 运行环境支持 GPU 或仅支持 CPU，**When** 用户启动训练或测试，**Then** 系统应根据配置选择可用设备并给出可追踪日志。

---

### User Story 2 - 执行目录级批量变化检测 (Priority: P2)

业务用户选择模型文件、前时相目录、后时相目录和结果保存目录后，系统自动匹配同名文件并对整批影像生成变化掩膜、轮廓叠加图和推理记录。

**Why this priority**: 批量推理是将训练模型用于实际遥感生产数据的关键能力。

**Independent Test**: 使用包含多组同名影像的两个目录执行批量推理，验证每组影像都有对应掩膜、轮廓叠加图和记录。

**Acceptance Scenarios**:

1. **Given** 前时相目录和后时相目录包含多个同名影像，**When** 用户启动批量预测，**Then** 系统逐对处理影像并在输出目录保存结果。
2. **Given** 某些影像只存在于单侧目录，**When** 系统匹配文件，**Then** 系统跳过缺失配对并在推理记录中标注原因。
3. **Given** 用户选择不同模型文件，**When** 执行批量预测，**Then** 系统使用所选模型生成本次结果，不要求重启服务。

---

### User Story 3 - 通过 Web 浏览预测结果 (Priority: P3)

用户通过浏览器选择模型和目录、启动批量预测、查看处理进度，并逐张浏览前时相影像、后时相影像和变化检测结果。

**Why this priority**: Web 界面降低非开发用户使用门槛，并支撑人工判读变化位置。

**Independent Test**: 在浏览器中完成模型选择、目录输入、批量预测、进度查看和结果上一张/下一张浏览。

**Acceptance Scenarios**:

1. **Given** Web 页面已打开，**When** 用户选择已训练模型或自定义模型，**Then** 页面显示当前模型选择并用于后续预测。
2. **Given** 批量预测正在执行，**When** 用户查看页面，**Then** 页面显示处理进度和当前状态。
3. **Given** 预测已完成，**When** 用户浏览结果，**Then** 页面左侧显示前时相影像、右侧显示后时相影像、中间显示变化轮廓叠加结果，并支持上一张和下一张切换。

---

### User Story 4 - 以透明轮廓保留地物细节 (Priority: P4)

人工判读用户查看变化结果时，系统从变化掩膜中提取变化区域边界，仅显示轮廓线，轮廓内部保持透明，避免实心掩膜遮挡原始遥感影像细节。

**Why this priority**: 透明轮廓展示是结果可解释性和人工判读体验的关键验收点。

**Independent Test**: 对一张已知掩膜生成轮廓叠加图，验证变化区域内部透明、边界清晰、原始影像内容未被实心遮挡。

**Acceptance Scenarios**:

1. **Given** 系统已生成二值变化掩膜，**When** 创建可视化结果，**Then** 系统提取变化边界并只叠加轮廓线。
2. **Given** 变化区域覆盖建筑、道路或植被，**When** 用户查看叠加图，**Then** 轮廓内部保持透明且地物纹理可见。

### Edge Cases

- 当前后时相影像尺寸不一致时，系统应按配置进行对齐或拒绝处理并记录明确错误。
- 当模型文件不存在、格式不兼容或加载失败时，系统应阻止预测并返回可理解错误。
- 当输入目录为空或没有同名影像对时，系统应结束任务并保存空结果说明。
- 当 GPU 不可用时，系统应允许 CPU 推理，但需要记录设备选择。
- 当单张影像推理失败时，批量任务应记录失败项并继续处理其余影像。

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: System MUST support training a remote sensing change detection model from pre-change image A, post-change image B, and change label datasets.
- **FR-002**: System MUST use DINOv2 pre-trained visual features as the backbone for the initial model implementation.
- **FR-003**: System MUST share backbone weights between pre-change and post-change image feature extraction paths.
- **FR-004**: System MUST output pixel-level change masks for image pairs.
- **FR-005**: System MUST support train, validation, test, model checkpoint saving, training logging, and metric reporting.
- **FR-006**: System MUST save both the best-performing model and the final model for each training run.
- **FR-007**: System MUST support GPU inference, CPU inference, and mixed precision training when the environment supports them.
- **FR-008**: Users MUST be able to provide a model file, pre-change image directory, post-change image directory, and output directory for batch prediction.
- **FR-009**: System MUST automatically match pre-change and post-change images by identical file name.
- **FR-010**: System MUST save change masks, contour overlay visualizations, and inference records to the user-specified output directory.
- **FR-011**: System MUST provide a browser-accessible interface for model selection, directory input, batch prediction, progress display, and result browsing.
- **FR-012**: Users MUST be able to switch between trained models and custom model files without restarting the system.
- **FR-013**: Result browsing MUST display pre-change image, contour-based change result, and post-change image simultaneously.
- **FR-014**: Change visualization MUST extract boundaries from predicted masks and render only transparent interior contour lines, never a solid filled mask overlay.
- **FR-015**: System architecture MUST provide a model registry and unified inference interface for future ChangeFormer, BIT, SNUNet, and TinyCD integrations.
- **FR-016**: System MUST manage training, inference, model, and visualization parameters through configuration files.
- **FR-017**: System MUST log recoverable batch prediction errors without aborting the entire batch.

### Key Entities *(include if feature involves data)*

- **Dataset Sample**: A paired pre-change image, post-change image, and optional label used for training, validation, testing, or inference.
- **Training Run**: A model training execution with configuration, checkpoints, logs, best model, final model, and metrics.
- **Model Artifact**: A trained or custom model file with metadata needed for loading and inference.
- **Batch Prediction Job**: A directory-level inference request with selected model, input directories, output directory, progress, status, and per-file records.
- **Prediction Result**: Output for one image pair, including change mask path, contour overlay path, source image paths, status, and errors if any.
- **Visualization Overlay**: A contour-only rendering derived from a prediction mask and composited over a source image.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: A complete training run produces best model, final model, log file, and test metrics without manual file movement.
- **SC-002**: A batch prediction job processes all valid same-name image pairs in the selected directories and records every skipped or failed item.
- **SC-003**: For every successful prediction, the output directory contains a change mask, contour overlay image, and machine-readable inference record.
- **SC-004**: Web users can complete model selection, directory entry, prediction start, progress review, and result navigation in one browser session.
- **SC-005**: Visualized change areas show visible boundaries while preserving original image content inside the boundary.
- **SC-006**: A new model family can be registered behind the unified inference interface without changing batch prediction or Web result browsing flows.

## Assumptions

- Target users are researchers and remote sensing analysts working on local or server-side image directories.
- Initial delivery targets local filesystem paths rather than cloud object storage.
- Training datasets follow a paired-directory layout for pre-change images, post-change images, and labels.
- Web directory selection is implemented as path input on the server host, not browser-native upload of large datasets.
- Authentication and multi-user permissions are out of scope for the first version.
