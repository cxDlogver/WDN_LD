# 《问答建设草案》SFLI 与完整检测工作流代码调整计划

## 1. 目标与范围

以 [问答建设草案.md](../../documentation/问答建设草案.md) 的 2.1–2.4、问题 1–12 及 D97–D108 为依据，核对当前仓库实现，给出可直接执行的代码调整计划。

- 已落地部分（问题 1–3）：`benchmark.py → datasets/l_town/metadata.py`、泵校准场景/缓存/模型重命名与跨区配对、DHFC 文件拆分与压力表新命名、`baseline_feedback.py` 迁入 SFLI、删除 `validation.py` / `assemble.py` / 验证 CSV 等。后续计划以这些现成实现为前提，不重复建设。
- 待实施部分（2.4、问题 4–12）：SFLI 模块拆分与职责重构、参数集中与校验、序贯检测器内部重构与等价验证、动态基线反馈接口与记录迁移、统一结果协议与持久化、完整检测工作流与 CLI、实验/定位/消融调用迁移、Notebook 第 3、4 章。计划按草案 P00–P07（T01–T40）分阶段实施。
- 约束：不修改 `history/`；不引入新配置框架；先建立基线再重构；算法默认行为、阈值、状态转移、反馈效果应保持等价（草案明确允许的非法输入显式报错与接口变化除外）。

## 2. 草案准确性、合理性分析

### 2.1 经核对准确、可直接执行的判断

| 草案内容 | 当前代码核对结果 |
| --- | --- |
| 问题 1–3 的模块迁移、命名与 DHFC API | 已实现：`datasets/l_town/metadata.py` 惰性加载；`experimental_results/leak_detection/` 为 2 个模型 + 12 份 `pressure_diff_<network>_<period>_<status>.pickle`；DHFC 目录仅保留 `pump_response_model.py`、`pressure_correction_workflow.py`、`__init__.py`；`baseline_feedback.py` 已在 SFLI 下；`validation.py`、`assemble.py`、验证 CSV 已删除 |
| 问题 4：`detector.py` 需重命名为 `sequential_detector.py`；`monitoring.py` 混入了区域检测、流程编排和 RFLOMA/消融依赖 | 准确：现 `detector.py` 仍以 `run()` 为入口；`monitoring.py` 中 `identify_zone`/`identify_case` 导入 `ablation_studies.detectors`、`rfloma.cases`，并直接读写旧 `handoff` 元组与 `leak_identification_<zone>.pickle` |
| 问题 5：`init_fis_params` 仍位于模糊推理模块、含定位参数、非法区域会静默回退 AB | 准确：`fuzzy_inference.py` 第 190–216 行 `init_fis_params(DMA="AB")` 非 `"C"` 全部返回 AB 参数；参数含 `top_p`、`max_leak`、`lasso_threshold`、`lasso_lambda`；`noise_tolerance_days=3`、`leak_days > 4`、`tolerate_noise` 仍在 `detector.py` 中硬编码/以单独参数传入 |
| 问题 6：检测器状态使用字典、旧变量名、逐日拼接压力表 | 准确：`detector.py` 使用 `state_store` 字典、`fix_pressure`/`fix_pressure_2`/`pressure_result`、`is_correction` 等旧名，`pressure_result` 通过逐日 `pd.concat` 累积；`is_leak`、`prev_state` 当前仅写入未见读取；`neg_cum` 仅作为中间负向值并在记录中初始化列，需按草案核实后清理 |
| 问题 7：每日反馈指令使用三个局部变量，覆盖类型/最早起始时间语义存在 | 准确：`detector.py` 用 `is_correction`、`is_flag`、`start_correction` 维护，类型最后写入覆盖、起始时间取 `min`；可等价改为 `BaselineFeedbackRequest` 数据类 |
| 问题 8：`apply_baseline_feedback` 仍耦合 `fis_result`、起始日期和占位/`model_correction` 记录 | 准确：现函数签名 `(fix_pressure_2, correction_value, fis_result, sensors, start_dt, end_dt, flag)` 同时完成占位行、`model_correction` 标记及压力更新；Neg 分支存在嵌套循环，需按草案拆分记录并做等价验证 |
| 问题 9：返回结果为元组/旧字段，报警压力取 `fix_pressure_2` 而非 `detection_pressure_diff` | 准确：`detector.run()` 返回 `(fis_result, fix_pressure_2, pressure_result[, correction_value])`；`monitoring.identify_zone` 取第二项 `corrected` 作为报警压力，与草案“取 `detection_pressure_diff`”不一致，需纳入基线对照确认影响 |
| 问题 10：完整工作流、`monitoring.py` 删除与定位解耦 | 准确：当前没有 `leakage_detection_workflow.py`；`rfloma/experiment.py`、`__main__.py`、`localization_evaluation/workflow.py` 仍依赖 `monitoring` 的 `identify_case`/`identify_zone` 与 handoff 元组；缺少 `leakage_detection_filename` 与 `detect` CLI 命令 |
| 问题 11：当前 Notebook 只有第 1、2 章；`fuzzy_inference.py` 含绘图方法 | 准确：`experiment.ipynb` 当前 18 单元格（第 1 章测量概览、第 2 章 DHFC 及函数关系），无 SFLI/完整检测章节；`LeakageFIS` 含 `plot_membership_functions`、`plot_confidence_series`；`fuzzy_inference` 与 `detector` 未返回推理/规则明细 |

### 2.2 草案中需修正/需明确的表述

1. **旧路径残留**：草案第 44 行仍写 `leak_detection/methods/wdn_ld/benchmark.py`（实际旧文件曾为 `leak_detection/methods/benchmark.py`，现已迁至 `datasets/l_town/metadata.py`）；第 50、52 行“原 `generate_annual.py`/“原 `workflow.py`”未带链接；第 110 行“原配置 原 `PUMP_DMA_AB.yalm`”有重复字。均不影响建设决策。
2. **验证 CSV 的 Notebook 引用**：草案第 185 行称删除“Notebook 引用”，但当前正式 Notebook 未引用两份 CSV，只有 `leak_detection/history/methods/experiment.ipynb` 历史归档存在 `./pumps_diff_Q.csv`；按不修改历史约束应明确为“正式 Notebook 无引用，不同步修改历史归档”。
3. **DHFC 工作流接口数量**：草案第 158 行称工作流提供 `prepare_pump_models()`、`generate_pressure_features()`、`run()`，当前实现另有 `combine_pressure_features()` 与 `predict_pressure_measurements()`（供 CLI `prepare` 与多漏扫参复用）；属于合理辅助接口，建议草案补列或标明辅助函数。
4. **Notebook 样式与路径描述与现状不一致**：草案第 557 行写“沿用现有宋体、Times New Roman……保存至 `experimental_results/figures/`”；当前 Notebook 实际字体为 Times New Roman + Microsoft YaHei（此前按要求调整），图件保存到 `leak_detection/analysis_outputs/runs/<run_id>/measurement_overview/`。代码计划按“沿用当前实际图样式（Times New Roman + Microsoft YaHei）+ 新章节图件落盘到草案指定位置或现有目录”需在实施前确定；见第 6 节决策。
5. **参数合法范围未完全明确**：草案第 277 行要求“非法参数值报错”，第 591 行又要求测试覆盖“零或负阈值”，两者边界需明确；计划按第 6 节给出明确校验规则与边界测试。
6. **报警压力取数口径的潜在行为变化**：当前 `monitoring.identify_zone` 用 `fix_pressure_2`（工作压力序列）生成报警压力；草案问题 9 改为 `detection_pressure_diff`（每日反馈前快照）。这会改变定位输入，可能影响历史 RFLOMA 评分；草案同时要求“不改变任何检测计算”，故需在 P00 记录旧实现基线，并在 P04 对照验证，确认变化属于预期接口变化还是必须保持旧结果。
7. **输出路径与历史回退**：草案问题 9/10 将正式检测结果统一到 `experimental_results/leak_detection/`，并禁止新正式链路回退历史产物；当前 `paths.detection_result_output` 仍指向 `analysis_outputs/runs/<run_id>/rfloma/`，且 `handoff_input` 允许回退历史 `detection_to_localization`。需在路径迁移中明确旧归档仅保留给历史图表复现，不进新正式读取链路。

### 2.3 合理性结论

- 问题 4–12 的职责边界（SFLI 算法 / 基线反馈 / 根目录完整工作流 / 消融与实验编排 / 定位评价解耦）合理，解决当前 `monitoring.py` 反向依赖 `rfloma` 与 `ablation_studies`、参数混用及结果元组耦合问题。
- 分阶段 P00–P07（先冻结基线、再做等价重构、最后迁移调用与 Notebook）风险可控；关键前提是每一步都做与旧实现的数值等价核对，尤其是 `detector` 状态机、`apply_baseline_feedback` 负向分支、报警压力取数口径。
- 草案中个别路径、字体与输出目录表述滞后于当前仓库，应在实施时以本计划第 6 节决策为准并同步修正说明文档。

## 3. 当前实现基线（规划依据）

- SFLI 现状文件：
  - `leak_detection/methods/sequential_fuzzy_leakage_identification/fuzzy_inference.py`：`LeakageFIS`（27 条规则、隶属函数、`update_params`、`evaluate_point/evaluate_series`、绘图方法）、`compute_multiscale_features`（输出 `origin_data/diff_1/diff_4/diff_7`）、`init_fis_params`。
  - `detector.py`：`run(fix_pressure, fis_param, sensors=None, *, tolerate_noise=True, return_feedback=False)`，返回 `(fis_result, fix_pressure_2, pressure_result[, correction_value])`；`collect_leak_detection_times(fis_result)` 返回 `(leak_flag_times, detection_flag_times)`，列名 `time/sensors` 与 `time/sensors/max_leak_time`。
  - `baseline_feedback.py`：`apply_baseline_feedback(fix_pressure_2, correction_value, fis_result, sensors, start_dt, end_dt, flag)`，内含占位行、`model_correction` 标记与压力/偏移更新。
  - `monitoring.py`：`identify_zone(zone, pressure, variant)` 返回 `(states, corrected, alarm_pressure, alarms)`；`identify_case(name, pressure=None)` 按 `rfloma.cases.CASES` 写 handoff；导入 `ablation_studies`、`rfloma.cases`。
- 下游消费现状：
  - `rfloma/experiment.py`：`run_scenario`/`run_case` 调 `identify_zone`/`identify_case`，落盘 `handoff_output`，再调 `localization_evaluation.workflow.evaluate_zone/evaluate_case`。
  - `localization_evaluation/workflow.py`：`evaluate_case` 从 `handoff_run_input` 读 pickled 四元组 `(_, _, pressure, _)`。
  - `rfloma/diagnostics.py`：`ConcurrentLeakDiagnostic.detection()` 调旧 `run()` + `collect_leak_detection_times`，并从 `fis_params` 读取 `max_leak`、`lasso_lambda`、`lasso_threshold`。
  - `rfloma/optimize.py`：`fitness_function` 调 `init_fis_params(dma)`；`rfloma/benchmark_sweep.py` 构造含 `lasso_*`、`thresh_add` 的参数字典；`rfloma/multiple_leak_sweep.py` 使用 `DMA_AB_sensors` 与 `predict_pressure_measurements`，不直接调用 SFLI，不在本次 SFLI 重构改动范围内。
  - `ablation_studies/detectors.py`：`run_no_state` 调旧 `run(..., tolerate_noise=False)`；`run_no_fis` 返回旧 `(states, daily, daily.copy())`。
  - `paper_figures.ipynb`、`leak_localization/methods/experiment.ipynb`：仍导入旧 `detector.run`/`init_fis_params`/`collect_leak_detection_times` 并解包旧返回值。
- 路径/CLI 现状：
  - `paths.py`：`handoff_input/handoff_run_input/handoff_output`、`detection_result_output`（`analysis_outputs/runs/<run_id>/rfloma`），尚无 `leakage_detection_filename` 与统一检测结果路径；`pressure_correction_workflow` 已有 `generate_pressure_features(network, year)`、`combine_pressure_features()`、`run()`，尚无 `prepare_pressure_features(network, period, rebuild=False)`。
  - `__main__.py`：`sfli` 调 `monitoring.identify_case`；`localization-evaluation` 调 `evaluate_case`；无 `detect` 命令，`sfli` 不支持 `--network/--period`。

## 4. 分阶段代码调整计划

### P00 基线冻结与回归夹具（T01–T04）

1. 在改动 SFLI 前，用当前代码在小型合成压力输入及现有 2018 样本上生成基准快照，保存到 `tests/fixtures/sfli_baseline/`（或测试内嵌小表），至少包含：
   - 正常有泄漏/无泄漏日序列、边界起始窗口、零/负阈值、无效/并列状态、连续噪声、同一天多传感器多触发、基线反馈 Leak/End/Neg、部分重置；
   - `detector.run` 的 `fis_result`（旧字段）、`fix_pressure_2`、`pressure_result`、`correction_value`；
   - `collect_leak_detection_times` 两张时间表；
   - `monitoring.identify_zone` 的 `alarm_pressure`（含 no-removal）以及一组完整 RFLOMA 案例的告警/评分快照（可用现有 `experimental_results/historical` 或现有缓存，若本地缺失则仅合成输入）。
2. 新增 `tests/test_sfli_equivalence.py` 的旧实现参考辅助（冻结当前算法片段，不依赖历史目录），用于重构后逐字段比对。
3. 运行 `pytest -q tests` 记录当前基线通过状态。

### P01 模糊推理与参数模块（T05–T10）

文件：`leak_detection/methods/sequential_fuzzy_leakage_identification/fuzzy_inference.py`、新建 `sequential_detector.py` 的骨架、新建 `localization_evaluation/parameters.py`（或等价模块）。

1. `fuzzy_inference.py`：
   - 删除 `init_fis_params()`（迁入 `sequential_detector.py`）；保持 `LeakageFIS` 内规则表 27 条、隶属函数、`update_params` 逻辑不变。
   - 将 `LeakageFIS.plot_membership_functions`、`plot_confidence_series` 移出业务模块（绘图迁移到 Notebook；模块仅保留数值计算）。
   - 按问题 9 字段映射改造输出列：`compute_multiscale_features` 返回 `reference_pressure_diff/diff_1d/diff_4d/diff_7d`；`evaluate_series` 输出 `reference_pressure_diff/state/leak_score/end_score/noise_score`（不再含 `origin_data/State/Leak/End/Noise`）。
   - 在 `LeakageFIS.evaluate_point`/`evaluate_series` 增加可选的细节采集：实际阈值 `TH_DIFF1/4/7`、三个特征的 `ND/Z/PD` 隶属度、27 条规则得分；由调用方决定是否保存，默认不增加结果字段。
   - 不在本模块出现 `"AB"/"C"` 区域名。
2. 新建 `sequential_detector.py`：
   - 将 `init_sfli_params(zone="AB")` 放在本文件，返回独立字典，默认值按草案表：`leak_thresh` 0.20/0.80、`th_diff1` 0.25/1.00、`th_diff4` 0.01/0.10、`th_diff7` 0.20/0.20、`tolerate_noise=True`、`noise_tolerance_days=3`、`min_leak_days_for_noise=5`；不再包含 `top_p/max_leak/lasso_threshold/lasso_lambda/thresh_add`。
   - 提供参数合并/覆盖函数 `resolve_sfli_params(zone, overrides=None)`：未知区域抛 `ValueError`；未知参数键抛 `KeyError/ValueError`；按第 6 节规则校验类型/范围；每次返回新对象，禁止跨调用共享污染。
   - 保持 `LeakageFIS(thr_diff1, thr_diff4, thr_diff7)` 只接收数值阈值，不接收区域名。
3. 定位参数：新建 `localization_evaluation/parameters.py`（或置于 `localization_evaluation` 现有入口），定义定位默认参数 `DEFAULT_LOCALIZATION_PARAMS = {"max_leak": 5, "lasso_threshold": 0.2, "lasso_lambda": 0.01}`；核实 `top_p`、`thresh_add` 无实际消费后清理（`thresh_add` 仅在 `benchmark_sweep.py` 写参数与对 `leak_thresh` 做加法，若仅为实验组合应由实验调用方显式合并或记录为实验元数据，不进入 SFLI 参数）。`ConcurrentLeakDiagnostic` 改从定位参数取值，不再读取 `fis_params` 中的定位键。
4. 更新 `ablation_studies/detectors.py`：`run_no_fis` 适配新返回协议；`run_no_state` 改为基于 `detect_leakage(...)` 的参数覆盖实现或保留等价封装，保证模式切换不改算法。

### P02 序贯检测器重构（T11–T16）

文件：`sequential_detector.py`（原 `detector.py` 删除；不保留旧模块/兼容转发）。

1. 重命名所有内部变量按草案问题 6 表：`input_pressure_diff`、`daily_pressure_diff`、`working_pressure_diff`、`detection_pressure_diff`、`baseline_offset`、`current_day_pressure`、`recent_pressure_window`、`sensor_pressure_window`、`sfli_params`、`fuzzy_inference`、`sensor_detection_records`、`daily_fuzzy_result`、`sensor_states`、`sensor`、`sensor_state`、`current_fuzzy_state`、`feedback_required`、`feedback_type`、`feedback_start_time` 等。
2. 在 `sequential_detector.py` 内定义：
   - `@dataclass SensorDetectionState`（字段按草案，使用语义名 `previous_fuzzy_state/in_leak/leak_start_time/negative_pressure/accumulated_leak_pressure/leak_days/consecutive_noise_days`，移除核实后无消费的 `is_leak`/独立 `prev_state`）；
   - `@dataclass BaselineFeedbackRequest`（`feedback_type`、`start_time`、`required` 属性、`update` 方法，保持“最后写入覆盖类型、起始取最早”的行为）。
3. 主入口 `detect_leakage(input_pressure_diff, zone="AB", *, params=None, return_details=False) -> LeakageDetectionResult`：
   - 校验 `zone ∈ {"AB","C"}`；通过 `init_sfli_params`/`resolve_sfli_params` 初始化独立参数；传感器列表取 `datasets/l_town/metadata.py` 的 `DMA_AB_sensors`/`DMA_C_sensors`（保持顺序）。
   - 计算日均压力差一次，`working_pressure_diff = daily_pressure_diff.copy()`；`detection_pressure_diff` 预分配完整日期索引与列，每日写入反馈前快照。
   - 保持日期外循环、传感器内循环、状态更新、累积阈值（`min_leak_days_for_noise` 替换 `leak_days > 4`）、噪声容忍天数参数、反馈条件与重置范围完全等价；`detect_leakage` 返回结果对象，不返回裸元组。
   - 辅助函数按草案候选拆分（`_initialize_sensor_states`、`_evaluate_sensor`、`_update_sensor_state`、`_record_leak_detection`、`_record_baseline_feedback`、`_reset_sensor_states`、`collect_leak_detection_times`/结果整理），不引入状态机框架。
4. 等价验证：对照 P00 基线，逐日逐传感器比对状态、报警标记、起始/检测时间表、`detection_pressure_diff`、工作压力、偏移，要求数值一致（浮点完全一致；若因重排产生差异须定位并消除）。

### P03 动态基线反馈拆分（T17–T20）

文件：`sequential_fuzzy_leakage_identification/baseline_feedback.py`、`sequential_detector.py`。

1. `baseline_feedback.py` 仅保留基线计算与原地压力更新：
   - 实现 `apply_baseline_feedback(working_pressure_diff, baseline_offset, sensors, feedback_time, feedback_type) -> pd.Series`；Leak/End 合并处理，Neg 用向量化最小负值处理，非法 `feedback_type` 显式报错；沿用草案候选实现并保持 `baseline_offset.loc[feedback_time:, sensors]` 和 `working_pressure_diff.loc[:, sensors]` 更新语义。
2. 将反馈记录/占位迁入 `sequential_detector._record_baseline_feedback()`：
   - 反馈日期范围 `pd.date_range(feedback_start_time, feedback_time, freq="D")` 仅生成一次；
   - 缺失日期占位行、`model_correction`→`baseline_feedback_flag=True` 标记、实际反馈量写入 `baseline_feedback_records`（每反馈每传感器一行）保留原记录语义；
   - 调用顺序保持“保存当日检测快照 → 记录反馈区间 → 应用基线反馈 → 按原条件重置状态”。
3. 等价验证：对 Leak/End/Neg、多传感器同时为负、无修正（`minimum_pressure_diff >= 0`）、缺失日期占位、重复反馈等用例，对比旧 `fis_result/fix_pressure_2/correction_value` 与新结果；特别注意旧 Neg 嵌套循环与新向量化在压力/偏移上的差异，如出现非零差异必须以旧行为基线为准定位（或按草案说明记录是否为 bug 修复）。

### P04 结果协议、字段与持久化（T21–T25）

文件：`sequential_detector.py`、`paths.py`、相关测试。

1. 在 `sequential_detector.py` 定义数据类：
   - `LeakageDetectionDetails`: `daily_pressure_diff`、`working_pressure_diff`、`baseline_offset`、`sensor_detection_records`、`fuzzy_inference_records`、`fuzzy_rule_scores`、`baseline_feedback_records`；
   - `LeakageDetectionResult`: `zone`、`sfli_params`、`leak_start_records`、`alarm_records`、`detection_pressure_diff`、`alarm_pressure_diff`、`details: LeakageDetectionDetails | None = None`。
2. 字段映射按草案问题 9 表执行：
   - `sensor_detection_records` 字段：`reference_pressure_diff`、`diff_1d/diff_4d/diff_7d`、`state`、`leak_score/end_score/noise_score`、`accumulated_leak_pressure`、`leak_days`、`leak_start_flag`、`alarm_flag`、`baseline_feedback_flag`；删除无消费的 `neg_cum`；
   - `fuzzy_inference_records`（按传感器、日期）：记录实际阈值、三类隶属度、原始模糊状态、特征值；
   - `fuzzy_rule_scores`（按传感器、日期）：固定 27 条规则列，记录对应得分；
   - `baseline_feedback_records`（每次反馈每传感器一行）：日期、类型、起始日期、各传感器修正量；
   - 时间汇总表：`leak_start_records`（`leak_start_time`, `sensors`）、`alarm_records`（`alarm_time`, `sensors`, `latest_leak_start_time` 替换 `max_leak_time`）；
   - `alarm_pressure_diff`：报警日期及区域全部传感器的 `detection_pressure_diff`；`no-removal` 变体的压力选择由实验/消融模块负责。
3. 持久化协议：
   - 只保存普通字典（含 `zone/network/period/variant/sfli_params/leak_start_records/alarm_records/detection_pressure_diff/alarm_pressure_diff`；`details` 可选，默认不含详情）；
   - `paths.py` 新增 `leakage_detection_filename(network, period, variant, zone)` 与输出路径解析：校验 `network ∈ {ideal,real}`、`period ∈ {2018,2019,2018_2019}`、`variant ∈ {full,no-correction,no-removal,no-fis,no-state}`、`zone ∈ {AB,C}`，格式 `leak_detection_<network>_<period>_<variant>_<zone>.pickle` 输出到 `experimental_results/leak_detection/`（复用 `prepared_output`/`save_pickle`，不覆盖不同 variant 结果）；
   - 旧 handoff 元组写入/正式读取链路移除或仅保留历史图表只读兼容；不保留旧结果字段兼容层。
4. 测试：序列化/反序列化、字段映射、时间表、详情开关不改变结果、非法文件名参数报错。

### P05 完整泄漏检测工作流与 DHFC 按需准备（T26–T30）

文件：`dynamic_hydraulic_feature_correction/pressure_correction_workflow.py`、新建 `leak_detection/methods/leakage_detection_workflow.py`、`__main__.py`、`paths.py`。

1. `pressure_correction_workflow.py` 增加 `prepare_pressure_features(network, period, *, rebuild=False) -> pd.DataFrame`（或等价按需接口）：
   - 校验 `network/period`；`period` 为 `2018`/`2019` 时检查年度 `raw`/`corrected` 产物，不存在或 `rebuild=True` 时调用 `generate_pressure_features(network, year)`；
   - `period="2018_2019"` 时确保 2018、2019 年度产物（必要时重建）后调用 `combine_pressure_features`，返回合并 `corrected` DataFrame（或同时提供 raw 读取入口）；
   - 明确文件存在不代表版本一致，不建复杂缓存框架；保持各年度分别 DHFC、合并后一次 SFLI，不按年度重置状态。
2. 新建 `leakage_detection_workflow.py`：
   - 入口签名按草案：
     `run_leakage_detection(network="ideal", period="2018_2019", *, sfli_params_by_zone=None, return_details=False, save_results=True, rebuild_pressure=False) -> dict[str, LeakageDetectionResult]`
   - 流程：`prepare_pressure_features(...)` → 对 `AB`/`C` 调用 `detect_leakage`（可传分区参数覆盖）→ 组装 `{"AB": ..., "C": ...}` → `save_results=True` 时用统一持久化字典写到 `leakage_detection_filename`（`variant="full"`）；不导入 `rfloma`、`ablation_studies`、定位模块；不重复实现算法。
   - 提供过程数据返回：`return_details` 透传 `detect_leakage` 详情（默认不影响计算结果）。
3. `__main__.py`：
   - 新增 `detect` 完整命令，支持 `--network ideal --period 2018_2019`（及 `--no-save/--return-details` 等按需参数，具体参数实施时固定）；
   - 保留 `dhfc`、`sfli`、`localization-evaluation`、`ablation`、`run` 语义；`sfli`/`detect` 场景参数按草案支持；不改变其他命令帮助结构。

### P06 调用方、消融与定位评估迁移（T31–T35）

1. **删除 `monitoring.py`**；将内容按职责拆分：
   - 分区检测/结果整理：`sequential_detector.py`；
   - 完整流程编排与产物保存：`leakage_detection_workflow.py`；
   - 实验配置与变体调度：`ablation_studies`（新建/扩展 `ablation_studies/workflow.py` 或 `detectors.py`）与 `rfloma`。
2. 新建消融适配层（草案表）：`full`（正式 `run_leakage_detection`/`detect_leakage`）、`no-correction`（使用 `raw` 压力差）、`no-removal`（正式检测结果不变，定位阶段改用原始日均输入压力差）、`no-fis`（调用已有无模糊检测器并适配 `LeakageDetectionResult`，不改算法）、`no-state`（正式 `detect_leakage` + 覆盖 `tolerate_noise=False`）；不向 `leakage_detection_workflow.py` 传 `variant`。
3. `localization_evaluation/workflow.py`：`evaluate_case`/`evaluate_zone` 改为读取统一检测结果字典的 `alarm_pressure_diff`（不再解包旧四元组/主动回退历史）；按 `rfloma.cases` 映射到新结果文件；保持 300 m 空间门限、评分及 AB 先处理等原行为。
4. `rfloma/experiment.py`、`cases.py`、`rfloma/diagnostics.py`、`optimize.py`、`benchmark_sweep.py`、`__main__.py`：
   - 不再导入 `monitoring`；实验用例通过新工作流/消融适配层产生检测结果并按新文件名保存/读取；`run_scenario` 复用新 `detect_leakage`。
   - `cases.py` 增加用例到 `(network, period, variant)` 的映射（baseline→ideal/full、no-correction→ideal/no-correction、no-removal→ideal/no-removal、no-fis→ideal/no-fis、no-state→ideal/no-state、transfer→real/full、2019→ideal/2019/full）。
   - `diagnostics.py` 改用 `detect_leakage` 新接口与结果对象，`fis_params` 仅含 SFLI 参数；定位参数（`max_leak/lasso_threshold/lasso_lambda`）单独从 `localization_evaluation.parameters` 传入/读取；清理 `top_p/thresh_add` 无效参数。
   - `optimize.py` 用 `init_sfli_params` 生成候选并按草案显式覆盖；`benchmark_sweep.py` 参数组合分离检测与定位参数，保留搜索范围与目标。
5. 代码/文档引用更新：`paths.py` 删除/隔离旧 handoff 正式链路（历史 `handoff_input` 仅可用于明确的历史图表读取并标注不用于新正式检测）；`paper_figures.ipynb`、`leak_localization/methods/experiment.ipynb` 改为新接口；README、复现手册、数据说明同步命令与模块路径。

### P07 Notebook 第 3、4 章与验收（T36–T40）

文件：`leak_detection/methods/experiment.ipynb`、`paper_figures.ipynb`、说明文档。

1. `experiment.ipynb` 保留第 1、2 章（含现有测量概览、DHFC 及 2.3 函数关系），新增：
   - 第 3 章 SFLI（2018 ideal `corrected` 压力差，调用 `detect_leakage(zone=..., return_details=True)`）：
     - 3.1 输入压力差与 1/4/7 日差分（四行两列时序图）；
     - 3.2 动态阈值与隶属函数（实际阈值时序、代表日期隶属函数/隶属度）；
     - 3.3 27 条规则推理（规则得分、三类状态得分、原始状态色带）；
     - 3.4 序贯状态与泄漏判定（检测压力、累积量、持续天数、处理后状态、起始/报警标记，共享时间轴）；
     - 3.5 动态基线反馈（日均输入、检测快照、累计偏移、反馈区间、实际反馈事件）；
     - 3.6 两区结果（`leak_start_records`、`alarm_records`、`alarm_pressure_diff`、报警次数）。
     - 说明：draft 表 3.1 写“DHFC 输入、日均压力及实际检测记录的 1、4、7 日差分”，实现时按该定义取 `LeakageFieldDetails`/推理记录；代表测点 `n54`、`n1`。
   - 第 4 章完整检测（2018_2019 ideal，调用 `run_leakage_detection`）：4.1 场景配置、4.2 完整流程、4.3 漏量与报警时间线、4.4 两区分区结果汇总；默认保存正式结果。
   - 每章每区域只执行一次主要检测，后续图表复用结果；不混入定位计算；绘图函数直接调用正式计算函数，不复制算法/不重新推理。
   - 图件按现有模板比例/导出 PNG+PDF；按第 6 节决策确定输出目录与字体。
2. `paper_figures.ipynb` 适配新检测结果/接口（定位、消融、迁移与综合评价）；删除旧 handoff 元组/旧函数调用（历史归档图所需读取按只读兼容处理）。
3. 图件/表 CSV 输出、Notebook 顺序执行通过；说明文档（`leak_detection/methods/目录结构与复现说明.md`、`README.md`、`documentation/reproducibility/RFLOMA复现与数据清单.md` 等）更新模块路径、CLI `detect`、第 3/4 章说明及新产物命名。

## 5. 明确接口契约（实施时定案）

| 接口/对象 | 计划契约 |
| --- | --- |
| `init_sfli_params(zone="AB")` | 位于 `sequential_detector.py`；返回新字典；默认值按问题 5 表；未知 zone 抛 `ValueError`；无定位参数 |
| `resolve_sfli_params(zone, overrides=None)` | 合并默认+覆盖；未知键抛 `KeyError`/`ValueError`；类型/范围校验（第 6 节）；不修改默认字典 |
| `detect_leakage(input_pressure_diff, zone="AB", *, params=None, return_details=False)` | 位于 `sequential_detector.py`；返回 `LeakageDetectionResult`（含 `details` 可选）；`zone` 决定传感器列表；不读写文件；参数独立 |
| `LeakageDetectionResult` / `LeakageDetectionDetails` | 字段按问题 6/9/11；不用裸元组；详情默认 `None` |
| `apply_baseline_feedback(working_pressure_diff, baseline_offset, sensors, feedback_time, feedback_type) -> pd.Series` | 只做基线更新并返回各传感器实际修正量；非法类型报错；记录/占位由 `_record_baseline_feedback` 负责 |
| `prepare_pressure_features(network, period, *, rebuild=False)` | `pressure_correction_workflow.py` 内；返回合并 `corrected` 压力差；按需生成年度/拼接；校验取值 |
| `run_leakage_detection(...)` | `leakage_detection_workflow.py` 入口，按问题 10 签名；返回 `dict[str, LeakageDetectionResult]`；不导入实验/消融/定位 |
| `leakage_detection_filename(network, period, variant, zone)` | `paths.py`；校验取值并返回规定文件名；`save_pickle`/`prepared_output` 落盘 |
| 变体适配 | 位于 `ablation_studies`；`no-fis`/`no-state`/`no-correction`/`no-removal` 语义按问题 10 表；不改正式工作流算法 |

## 6. 假设与决策（需在实施时保持）

1. **图件样式与输出路径**：当前 Notebook 图表样式为 `Times New Roman + Microsoft YaHei`（用户近期要求），草案“宋体”描述视为旧文案；新章节沿用当前 `chart_style` 与模板比例。输出路径优先按草案要求写入 `experimental_results/figures/`（新建路径 helper，CSV 按 run_id 组织）；为避免破坏已交付的 1/2 章产物，可同时保留现有 `analysis_outputs/runs/<run_id>/measurement_overview/` 生成逻辑，实施前在文档中明确此差异。
2. **参数校验范围**：实现 `leak_thresh >= 0`（0 允许作为边界，负数报错）；`th_diff1/th_diff4/th_diff7 >= 0`（负数报错）；`tolerate_noise` 必须 bool；`noise_tolerance_days`、`min_leak_days_for_noise` 必须非负整数；未知参数/未知 zone 报错。若草案评审认为 0 阈值非法，再统一收紧并调整边界测试。
3. **基线等价优先**：P00 快照是后续重构唯一对照；若报警压力由 `fix_pressure_2` 改为 `detection_pressure_diff` 导致历史 RFLOMA 评分变化，需单独记录并确认符合问题 9/10 定案，不得以“重构”名义静默改变算法结果。
4. **历史与兼容**：删除 `monitoring.py`、旧 `detector.py`、旧元组/旧字段兼容层；`history/` 不修改；历史归档文件仅在明确的历史图表复现逻辑中只读访问，新正式路径不回退历史产物；旧 `datasets/hydraulic_validation/` 空目录可清理但不影响功能。
5. **不新增配置文件或框架**：参数使用 Python 字典；规则得分/推理记录按需采集；不改变随机森林、模糊规则和阈值算法逻辑。

## 7. 验证与验收步骤

1. **基线等价**（P00 对照）：覆盖草案 T04/T16/T20/T23 场景：normal、无泄漏/无报警、边界起始窗口、零/负阈值错误、并列得分、噪声容忍、同日多触发、部分重置、Leak/End/Neg、缺失日期占位、部分负向反馈；数值优先完全一致，容差需说明来源且不改变决策。
2. **接口与协议测试**：`tests/` 新增/更新：
   - 参数初始化独立性与非法输入报错；
   - `detect_leakage` 返回 dataclass、详情开关不影响结果、结果时间索引/传感器顺序/字段映射；
   - `apply_baseline_feedback` 各反馈类型与 `baseline_feedback_records`；
   - `leakage_detection_filename` 合法/非法字段及读写；
   - `prepare_pressure_features` 复用/重建、跨年合并顺序；
   - `run_leakage_detection`（含 `save_results=False/rebuild_pressure/return_details/sfli_params_by_zone`）与 CLI `detect` 一致性；
   - 定位评估读取 `alarm_pressure_diff` 的兼容行为；消融五变体行为与旧结果对照（若本地数据可用）。
3. **静态与迁移检查**：活动代码/Notebook/测试/文档检索 `monitoring`、旧 `detector.run`、`init_fis_params`、`leak_identification_`、`max_leak_time`、`origin_data`、`leak_cum` 等旧接口/字段应清零（历史归档与明确只读历史引导除外）；`history/` 无变更。
4. **全量回归**：`python -m pytest -q tests` 全通过；`python -m wdn_ld.leak_detection.methods --help`、`detect`/`dhfc`/`sfli`/`localization-evaluation` 冒烟；使用 `.venv` 的 `wdn-ld` 内核顺序执行 `leak_detection/methods/experiment.ipynb` 全部单元通过，核对第 3、4 章图/表与当前实际数据一致；`paper_figures.ipynb` 关键单元语法/导入验证。
5. **文档同步**：README、`leak_detection/methods/目录结构与复现说明.md`、`documentation/reproducibility/` 相关清单更新新模块/CLI/产物命名；修正草案中旧路径与“宋体/Notebook 删除验证表引用”等不准确描述（在不改变定案的前提下）。
