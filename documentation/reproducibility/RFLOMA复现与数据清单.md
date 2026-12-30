# RFLOMA 复现与数据清单

本清单对应 ASCE 主稿及补充材料。RFLOMA 从压力特征识别新发泄漏，随后用告警压力计算重心并匹配真值。正式评分文件、定位明细和中间告警包可以按实验前缀逐一对应。 [方法与论文梳理](../../leak_detection/documentation/RFLOMA方法与实验梳理.md)

## 当前版本和历史迭代

| 内容 | 当前使用 | 历史记录 |
| --- | --- | --- |
| RFLOMA 代码 | [统一入口](../../leak_detection/methods/__main__.py)与[实验编排](../../experiments/RFLOMA/) | 旧版脚本与泵响应试验位于 `leak_detection/history/methods/`。 |
| RFLOMA Notebook | [完整实验与论文图表](../../experiments/RFLOMA/experiment.ipynb) · [运行说明](../../experiments/RFLOMA/README.md) | 完整运行无需本地历史归档。 |
| RFLOMA 论文 | [ASCE LaTeX 源稿](../../leak_detection/documentation/manuscript/asce_jwrpm/latex_source/)与[正式投稿包](../../leak_detection/documentation/manuscript/asce_jwrpm/submission_package/) | 历版稿件、中文草稿和投稿核对记录位于 `leak_detection/history/documentation/`。 |
| 定位和仿真 | [SARLL 代码](../../leak_localization/methods/multi_centroid/sarll/)和[定位实验 Notebook](../../experiments/SARLL/experiment.ipynb)及[情景生成](../../datasets/l_town/scenario_generation/) | 定位原型位于 `leak_localization/history/methods/prototypes/`，旧生成器位于 `datasets/history/l_town/scenario_generation/`。 |

检测与定位算法位于各阶段的 `methods/`，实验 Notebook 位于 `experiments/`，数据预处理位于 `datasets/data_preprocessing/`，Python 代码统一导入 `wdn_ld.*`。情景生成的现行脚本位于 `scenario_generation/simulation/`。表中的本地归档不随 Git 分发。早期文件清单见 [历史实验数据说明](history/历史实验数据说明.md)。

## 论文章节与代码目录

| 代码位置 | 读写与职责 |
| --- | --- |
| [data_preprocessing/](../../datasets/data_preprocessing/) | 将仿真工作簿转换为同名场景的测量缓存，并合并漏量真值。 |
| [pressure_correction_workflow.py](../../leak_detection/methods/dynamic_hydraulic_feature_correction/pressure_correction_workflow.py) · [leakage_truth.py](../../datasets/data_preprocessing/leakage_truth.py) | 生成年度与跨年压力差表，并合并两年漏量真值。 |
| [dynamic_hydraulic_feature_correction/](../../leak_detection/methods/dynamic_hydraulic_feature_correction/) | 训练泵响应模型并计算/扣除泵响应压力。 |
| [sequential_fuzzy_leakage_identification/](../../leak_detection/methods/sequential_fuzzy_leakage_identification/) | 运行多尺度模糊推理、序贯状态与门控累积，按反馈更新压力基线；`sequential_detector.py` 管理 SFLI 参数并返回统一检测结果与记录。 |
| [leakage_detection_workflow.py](../../leak_detection/methods/leakage_detection_workflow.py) | 完整检测入口，按需准备 DHFC 压力特征，调用 AB/C 两区 SFLI 并保存统一格式结果。 |
| [单重心定位](../../leak_localization/methods/single_centroid/) · [联合评价](../../experiments/RFLOMA/evaluation.py) | 根据报警压力和响应模板计算重心，匹配真实事件并合并评分。 |
| [ablation_studies/](../../experiments/RFLOMA/ablation_studies/) | 管理消融组顺序和表头，提供传统 CUSUM、关闭噪声容忍、无修正及无移除基线反馈的检测变体适配与保存。 |

## 输入与加工过程

| 层级 | 正式数据 | 加工和用途 |
| --- | --- | --- |
| 水力模型 | `L-TOWN_v2_Model.inp`、`L-TOWN_v2_Real.inp`及关闭水泵对照模型 `L-TOWN_v2_Model_PumpOff.inp` | 原标称模型为按 T1 水位自动启停的 Ideal Model，用于两年主实验与消融；PumpOff 保留相同管网参数但将 PUMP_1 初始状态设为关闭并移除两条启停规则。两年迁移与单年入口使用 Real Model 管网坐标。 [管网模型](../../datasets/l_town/network_models/) |
| 基准观测与真值 | `2018_real_leak.xlsx`、`2019_SCADA.xlsx`；`2018_leak_demand.csv`、`2019_leak_demand.csv` | SCADA 工作簿和原始真值是基准证据。两年的流量序列拼接并对空列补零，生成两年评分用 `leak_demands.csv`。事件时段由公共 [metadata.py](../../datasets/l_town/metadata.py) 按需从两份年度 YAML 提取，按连续时间边界合并为 `leak_data`；单年事件为 `leak_2019_data`。 [基准观测](../../datasets/l_town/benchmark_observations/) · [真值](../../datasets/l_town/benchmark_observations/leakage_ground_truth/) · |
| 年度有漏、无漏工况 | Ideal 的 `(no_)leak_dataset_{2018,2019}`，Real 的 `real_(no_)dataset_{2018,2019}` | 仿真工作簿保存在各场景的 `Measurements.xlsx`。按工作表缓存为 pickle 供压力建模。2018 无漏缓存由检测与定位共用。 [仿真场景](../../datasets/l_town/simulated_scenarios/) · [年度缓存与共享无漏基线](../../datasets/data_preprocessing/) |
| 泵响应校准与修正 | `pump_calibration_C.pickle`、`pump_calibration_AB.pickle`、`pump_response_model_AB.pickle`、`pump_response_model_C.pickle`；`strong_weak_leak_masking.pickle` | 前两份是工况差分与回归训练的输入，随后两份是已拟合的随机森林。[双漏场景](../../datasets/l_town/simulated_scenarios/strong_weak_leak_masking/)用于验证压力校正能否识别被强漏 `p461` 遮蔽的弱漏 `p427`。 [校准与验证输入](../../datasets/data_preprocessing/) · [泵响应模型](../../leak_detection/results/README.md) · |
| 实验压力 | `pressure_diff_<network>_<period>_<status>.pickle` | `raw` 为同年无漏基线减有漏压力，`corrected` 再扣除泵响应预测；`period` 可取 `2018`、`2019`、`2018_2019`。压力表按 15 分钟采样，检测时逐日聚合。压力表与两个泵模型均位于 `leak_detection/results/`。[检测实验说明](../../leak_detection/methods/目录结构与复现说明.md) |
| 评分与空间模板 | `leak_demands.csv`、`pipe_response_membership.csv` | 复现入口按年合并漏量，读取随仓库提供的[单管响应模板](../../experiments/RFLOMA/data/pipe_response_membership.csv)。 |

**从原始测量工作簿完整复现。** 在全新 `WDN_RUN_ROOT` 和独立 `WDN_RUN_ID` 下执行 `python -m wdn_ld.experiments reproduce --mse-backend paper`，程序会从 10 份 `Measurements.xlsx` 重训 33 个泵响应模型、生成全部压力特征并运行七组实验；随后执行 `python -m wdn_ld.experiments verify-reproduction` 核对七组得分、736 条分区报警、709 个位置和 66 行论文事件表。默认 `paper` 后端要求已验证的 Windows SDK UCRT（SHA-256 校验，可用 `RFLOMA_UCRT` 或 `--ucrt` 指定），`--mse-backend sklearn` 仅作为显式回退。

## 七组实验的代码和产物

所有组先按 AB、C 运行，再按原有顺序合并匹配和评分。每组的模型、压力文件和运行前缀列在 [experiment_cases.py](../../experiments/RFLOMA/experiment_cases.py)，跨阶段执行位于 [experiment.py](../../experiments/RFLOMA/experiment.py)。 [消融检测变体](../../experiments/RFLOMA/ablation_studies/detectors.py) · [定位与评分流程](../../experiments/RFLOMA/evaluation.py)

| 命令组 | 压力输入 | 相对于基准的实验操作 | 文件前缀 |
| --- | --- | --- | --- |
| `baseline` | `pressure_diff_ideal_2018_2019_corrected.pickle` | 完整 RFLOMA，Ideal Model，两年事件 | 无 |
| `no-dhfc-correction` | `pressure_diff_ideal_2018_2019_raw.pickle` | 去掉 DHFC 泵响应修正，改用未校正的原始压力差运行同一检测器；旧名 `no-correction` | `no_dhfc_correction_`（历史 `no_cor_`） |
| `no-baseline-rectification` | `pressure_diff_ideal_2018_2019_corrected.pickle` | 保留完整检测告警，仅将告警日定位输入换成未扣事件基线反馈的日均修正压力；旧名 `no-removal` | `no_baseline_rectification_`（历史 `no_re_`） |
| `no-fuzzy-inference` | `pressure_diff_ideal_2018_2019_corrected.pickle` | 去掉模糊状态推理，改用传统单侧 CUSUM；旧名 `no-fis` | `no_fuzzy_inference_`（历史 `no_fis_`） |
| `no-noise-tolerance` | `pressure_diff_ideal_2018_2019_corrected.pickle` | 关闭持续泄漏中的短暂噪声容忍，作为单独补充对照；旧名 `no-state` | `no_noise_tolerance_`（历史 `no_state_`） |
| `transfer` | `pressure_diff_real_2018_2019_corrected.pickle` | Real Model 两年迁移 | `real_` |
| `2019` | `pressure_diff_ideal_2019_corrected.pickle` | 单年压力与 Real Model 管网，使用 23 个事件及单年漏量真值 | `2019_` |

每个前缀对应三层结果。历史路径使用 `historical/`，新运行在同一位置的 `runs/<run_id>/` 写入。

| 层级 | 文件 | 内容 |
| --- | --- | --- |
| 统一检测结果 | `leak_detection_<network>_<period>_<variant>_{AB,C}.pickle` | 位于 `leak_detection/results/`。普通字典包含 `zone`、`network`、`period`、`variant`、实际生效 `sfli_params`、`leak_start_records`、`alarm_records`、`detection_pressure_diff`、`alarm_pressure_diff`，可选 `details`。定位评估直接读取 `alarm_pressure_diff`。历史 `<prefix>leak_identification_{AB,C}.pickle` 交接包仅在 本地 `leak_detection/results/historical/detection_to_localization/` 中只读保留。 |
| 定位 | `<prefix>leak_location_{AB,C}.pickle` | 重心、匹配管段、距离和区域评分。主组保存管段权重。旧 CUSUM 和 `no-noise-tolerance` 有各自的 pickle 布局，报表兼容两种历史日期结构。 [RFLOMA 定位明细](../../leak_localization/analysis_outputs/historical/rfloma/) |
| 联合评分 | `<prefix>leak_detection_ABC.pickle` | AB/C 事件表、TP、FP、总事件数、节水收益、巡检成本和经济得分。`ablation.csv`包含主稿四组，`transform.csv`包含 Ideal/Real。`experiment_summary.csv`由现行报表入口生成。 [RFLOMA 检测评分](../../leak_detection/analysis_outputs/historical/rfloma/) |
| 论文图与对比表 | `detection_table.csv`、`detection_table_real.csv`、`detection_table_2019.csv`、`common_events.csv` | [完整实验](../../experiments/RFLOMA/experiment.ipynb)输出事件表、时间线、消融与对比图。 |

补充材料单年实验的压力来源表述与归档入口仍有差异。复现采用表中可追踪的输入配对。主稿 19 个共同比较事件的外部方法结果由论文表格记录，同时保留其原始口径。

## 如何还原

如需从 INP 重新生成八组年度原始水力观测，先执行 `python -m wdn_ld.leak_detection.methods generate-annual --all --dry-run` 检查输入，再执行 `python -m wdn_ld.leak_detection.methods generate-annual --all`。使用新的 `WDN_RUN_ID`，之后以相同编号执行 `dhfc`。新生成数据是按现行配置仿真的结果，并非已经验证与历史缓存数值一致，也不替代基准观测或泄漏真值。[年度生成说明](../../datasets/README.md#年度数据生成)

在仓库根安装 `python -m pip install -e .`。随后可以在其他目录运行。`WDN_RUN_ID`用于关联不同阶段，建议重算和历史结果重建各用一个编号。

~~~powershell
# 从已保存的定位明细重算七组评分与论文指标表
$env:WDN_RUN_ID = "rfloma-rescore"
python -m wdn_ld.experiments report --from-localization

# 从年度压力和年度真值重新拼接输入，然后重跑七组实验
$env:WDN_RUN_ID = "rfloma-rerun"
python -m wdn_ld.leak_detection.methods prepare
python -m wdn_ld.leak_detection.methods run all

# 单独执行识别与定位，两步使用同一个运行编号
$env:WDN_RUN_ID = "rfloma-staged"
python -m wdn_ld.leak_detection.methods sfli baseline
python -m wdn_ld.leak_detection.methods localization-evaluation baseline

# 或直接运行完整 DHFC+SFLI 检测流程（保存 2018_2019 Ideal 两区正式结果）
python -m wdn_ld.leak_detection.methods detect --network ideal --period 2018_2019

# 单独运行主稿四组和生成其消融表
$env:WDN_RUN_ID = "rfloma-ablation"
python -m wdn_ld.leak_detection.methods ablation
~~~

`report` 默认读取七组归档评分。`report --run` 从指定运行编号汇总结果。`prepare --export-pressure-csv` 可在检测结果目录导出四份与跨年压力表同名的 CSV。`python -m wdn_ld.leak_detection.methods dhfc` 读取当前泵模型和年度仿真工作簿或缓存，重算年度压力再合并输入。归档泵模型来自 scikit-learn 1.3 系列，项目使用 1.3.2。历史论文复现以归档年度特征和已记录的案例输入为依据。

按论文章节拆分后，七组历史复跑的 14 份旧格式告警交接包、14 份定位明细和 7 份联合评分与拆分前的运行一致；这些旧交接包只作为历史图表只读输入保留。现行检测链路改为在 `leak_detection/results/` 保存统一检测结果字典（见上表），检测算法与默认参数保持原行为。消融和迁移 CSV 与历史版本逐字节一致。DHFC 从原有仿真缓存和泵模型重算的 12 份压力表与归档数值一致。 [复跑汇总](../../leak_detection/analysis_outputs/runs/rfloma-paper-stages-20261210/rfloma/experiment_summary.csv) · [复跑消融表](../../leak_detection/analysis_outputs/runs/rfloma-paper-stages-20261210/rfloma/ablation.csv) · [复跑定位明细](../../leak_localization/analysis_outputs/runs/rfloma-paper-stages-20261210/rfloma/)

## 数据清理边界

- 已删除 `pressure.csv`、`fix_pressure.csv`、`real_pressure.csv`、`real_fix_pressure.csv` 四份冗余导出。用年度 pickle 和现行预处理重建后，四份 CSV 的 SHA-256 与旧文件一致。
- 已删除 ASCE 工作目录内两个与实验结果区 SHA-256 一致的检测表副本。正式保留路径为 `leak_detection/analysis_outputs/historical/figures/`，冻结投稿包内的文件保留。
- 原始观测、年度仿真工况、已拟合泵模型、所有七组实验及定位证据继续支持复现。早期扫参和水力试验中尚未证明可完整还原的独有结果仍在历史位置。
- 共清理六个正式路径，释放的逻辑文件大小为 175,938,283 字节。移动与删除台账含文件数、大小和恢复来源。 [移动台账](../../.migration/rfloma-consolidation-moves.csv) · [清理台账](../../.migration/rfloma-consolidation-cleanup.csv)
