# WDN_LD 复杂城市供水管网多源并发泄漏检测与定位

阶段一采用 RFLOMA 从水力观测中识别新发泄漏。阶段二研究泄漏的位置与数量，包括 RFLOMA 原有的定位评估和 SARLL 的多源并发仿真评估。两个阶段以 L-Town 管网和仿真情景为基础，共用部分水力产物。

## 研究流程

| 入口 | 研究内容和产物 |
| --- | --- |
| [datasets/](datasets/README.md) | L-Town 管网模型、2018–2019 基准观测、泄漏真值、无漏及有漏仿真情景和情景生成，以及[源数据转换](datasets/README.md#源数据转换)。保留 LeakDB、LeakG3PD 外部基准。 |
| [leak_detection/](leak_detection/) | RFLOMA 检测方法、分析 Notebook、在线检测指标、消融和模型迁移。[RFLOMA 复现与数据清单](documentation/reproducibility/RFLOMA复现与数据清单.md) · [方法与论文（本地）](leak_detection/documentation/RFLOMA方法与实验梳理.md) |
| [leak_localization/](leak_localization/) | 单重心与多重心泄漏定位算法及结果。单重心结果 CSV 直接写入 `leak_localization/results/`。 |
| [experiments/](experiments/) | RFLOMA 与 SARLL 实验入口、消融和论文图件 Notebook。 |
| [leak_detection/results/](leak_detection/results/README.md) · [leak_localization/results/](leak_localization/results/README.md) | 检测与定位阶段结果数据：压力差、泵模型、管段响应模板、灵敏度矩阵、SARLL 聚类结果及单重心定位 CSV。 |
| [documentation/](documentation/) | [课题总览与开题](documentation/study_overview/)、[定位研究](documentation/leak_localization/)、[相关工作](documentation/related_work/)和[复现维护](documentation/reproducibility/)。 |

RFLOMA 的识别结果包含检测时刻和对应的传感器压力，原定位评估按这些时刻计算管段概率和泄漏重心。SARLL 使用多漏仿真情景、共享灵敏度矩阵和簇映射独立评估。

实验入口在 `experiments/` 下，算法分别位于两个阶段的 `methods/` 目录。早期脚本、Notebook 和原型按阶段归档在 `leak_detection/history/` 和 `leak_localization/history/`。

| 阶段 | 代码与说明 | Notebook |
| --- | --- | --- |
| 泄漏检测 | [命令行入口](leak_detection/methods/__main__.py) · [RFLOMA 实验手册](leak_detection/methods/目录结构与复现说明.md) | [完整实验与论文图表](experiments/RFLOMA/experiment.ipynb) · [运行条件与验收](experiments/RFLOMA/README.md) |
| 泄漏定位 | [单重心定位](leak_localization/methods/single_centroid/workflow.py) · [多重心定位](leak_localization/methods/multi_centroid/) · [SARLL 实验](experiments/SARLL/experiment.py) · [定位数据说明](leak_localization/results/README.md) | [管段聚类](experiments/SARLL/clustering.ipynb) · [并发泄漏定位](experiments/SARLL/experiment.ipynb) |
| 实验组织 | [RFLOMA 实验](experiments/RFLOMA/experiment.py) · [SARLL 实验](experiments/SARLL/experiment.py) · [命令行](experiments/__main__.py) | 由实验层组合检测、定位与评价 |

RFLOMA 当前论文源稿和冻结投稿包在 `leak_detection/documentation/manuscript/asce_jwrpm/`，早期论文和草稿在 `leak_detection/history/documentation/`。

## 管网模型命名

`datasets/l_town/network_models/` 中的 `L-TOWN_v2_Model.inp` 保留原标称模型的水箱水位自动启停规则；`L-TOWN_v2_Model_PumpOff.inp` 保留相同拓扑及水力参数，但 PUMP_1 初始关闭且移除自动启停规则。原标称模型文件名保持不变；仅关闭水泵对照模型由 `L-TOWN_v2_Model_2.inp` 重命名，模型内容未改动。`L-TOWN_v2_Real.inp` 的名称保持不变。本地旧数据根中的关闭水泵对照模型需同步使用新文件名。

## 运行与复现

公共 L-Town 元数据位于 [datasets/l_town/metadata.py](datasets/l_town/metadata.py)，年度泄漏事件在首次访问时从原有两份 YAML 配置按需加载；泵响应模型与压力特征工作流位于 [dynamic_hydraulic_feature_correction](leak_detection/methods/dynamic_hydraulic_feature_correction/)；完整检测流程入口为 [leakage_detection_workflow.py](leak_detection/methods/leakage_detection_workflow.py)，串联 DHFC 与两区 SFLI 并保存统一结果；两年压力拼接由 DHFC 工作流负责，漏量真值合并位于 [datasets/data_preprocessing/leakage_truth.py](datasets/data_preprocessing/leakage_truth.py)。传感器顺序和跨年事件口径保持不变。

仓库根目录的 [paths.py](paths.py) 统一管理数据集、检测、定位和实验路径。Python 模块与 Notebook 使用 `from wdn_ld import paths` 或从 `wdn_ld.paths` 导入所需函数。

[pyproject.toml](pyproject.toml) 将仓库根目录映射为 Python 包 `wdn_ld`，各阶段目录作为其子包（如 `wdn_ld.leak_detection.methods`、`wdn_ld.datasets.*`、`wdn_ld.leak_localization.methods.single_centroid`、`wdn_ld.experiments.RFLOMA`），命令行和 Notebook 使用同一套导入路径。在仓库根目录使用 Python 3.9 或 3.10 安装可编辑包。运行 Notebook 时使用 `python -m pip install -e ".[notebooks,reproduction]"`，再选择该环境的内核。

~~~powershell
python -m pip install -e ".[notebooks,reproduction]"
python -m wdn_ld.experiments --help
python -m jupyter lab experiments/RFLOMA/experiment.ipynb
~~~

- 检测命令：`python -m wdn_ld.leak_detection.methods prepare` 拼接年度压力特征与真值。`python -m wdn_ld.leak_detection.methods dhfc` 从年度仿真和泵模型重算压力特征并拼接输入；默认使用验证过的 SDK UCRT 兼容平方误差训练泵模型，可用 `--mse-backend sklearn` 显式回退，或用 `--from-workbooks --retrain-models` 从 10 份测量工作簿强制重训。`python -m wdn_ld.leak_detection.methods detect --network ideal --period 2018_2019` 运行完整 DHFC+SFLI 检测流程并保存两区统一结果。
- 检测与实验结果：`python -m wdn_ld.leak_detection.methods sfli baseline` 为七组实验中的指定案例生成 AB/C 统一检测结果（`leak_detection/results/leak_detection_<network>_<period>_<variant>_<zone>.pickle`）。`python -m wdn_ld.experiments localization-evaluation baseline` 读取同一运行编号与场景的统一检测结果，生成旧版定位明细与联合评分以兼容历史复现。用 `2019`、`transfer` 或 `all` 切换实验。
- 实验命令：`python -m wdn_ld.experiments run baseline` 运行检测、单重心定位与评分，输出四列 CSV `leak_localization/results/single_centroid_locations_AB.csv` 和 `single_centroid_locations_C.csv`（其他场景带病例标记如 `single_centroid_locations_no_baseline_rectification_AB.csv`）。`python -m wdn_ld.experiments ablation` 运行主稿四组消融：`no-dhfc-correction`、`no-baseline-rectification`、`no-fuzzy-inference` 和 `baseline`；补充组为 `no-noise-tolerance`。旧消融名（`no-correction`、`no-removal`、`no-fis`、`no-state`）仍作为兼容别名接受。`python -m wdn_ld.experiments report --from-localization` 从旧定位明细重算评分，`report --from-csv <位置目录>` 从四列定位 CSV 重算评分并保存得分，`report --run` 汇总当前运行的评分。
- 从原始测量工作簿完整复现：`python -m wdn_ld.experiments reproduce --mse-backend paper`（默认 `paper`，要求 Windows x64 和已验证的 SDK UCRT `ucrtbase.dll`；可用 `--ucrt` 指定路径）。运行后用 `python -m wdn_ld.experiments verify-reproduction` 审计七组得分、736 条分区报警、709 个位置和 66 行论文事件表；历史归档只读。
- 模板离线复现：`python -m wdn_ld.experiments.RFLOMA.offline.reproduce_pipe_response_membership build --run-id current-models` 从已有单漏测量生成候选 `pipe_response_membership.pickle`，不覆盖基准模板；旧路径 `python -m wdn_ld.experiments.RFLOMA.reproduce_pipe_response_membership build --run-id current-models` 继续转发到新实现。
- 数据生成命令：`python -m wdn_ld.leak_detection.methods generate-annual --all` 从两份年度泄漏配置和 Model/Real INP 生成八组年度水力数据。可用 `--dry-run` 查看计划；使用独立的 `WDN_RUN_ID`，不覆盖历史数据。详见[年度数据生成](datasets/README.md#年度数据生成)。
- `python -m wdn_ld.datasets.l_town.scenario_generation.simulation.annual --config pump_calibration_C.yalm` 生成 AB 区泄漏场景。将配置换为 `pump_calibration_AB.yalm` 即可生成 C 区泄漏场景。详见[水泵响应校准场景](datasets/README.md#水泵响应校准场景)。
- `python -m wdn_ld.datasets.l_town.scenario_generation.simulation.annual --config strong_weak_leak_masking.yalm` 复现 p461 强漏遮蔽 p427 弱漏的[双漏场景](datasets/README.md#强漏遮蔽弱漏)。
- `python -m wdn_ld.leak_detection.methods simulate --all --dry-run` 和 `python -m wdn_ld.leak_detection.methods simulate-multiple --all --dry-run` 分别预览 1,514 个单漏和 4,005 个多漏样本。详见[单漏和多漏批量复现](datasets/README.md#单漏和多漏批量复现)。
- `python -m wdn_ld.leak_detection.methods simulate --pipe p100 --type abrupt` 生成突发单管场景。`--full-nodes` 导出全节点压力。新情景存放在 `datasets/l_town/simulated_scenarios/runs/<run_id>/`。
- `python -m wdn_ld.experiments sarll --lambda 0.05 --min-leaks 1` 对一档 λ 评估 1–5 漏情景。`python -m wdn_ld.experiments sarll-report` 汇总历史结果，传入 `--input leak_localization/analysis_outputs/runs/<run_id>/sarll` 可指定新运行。

[源测量缓存](datasets/README.md#源数据转换)与场景同名，直接保存在 `datasets/data_preprocessing/`。压力差表和泵模型直接保存在 `leak_detection/results/`。相同输出根下各运行编号共用这些文件，分开保存时请设置不同的 `WDN_RUN_ROOT`。

`WDN_RUN_ID` 默认为 `local`。在 PowerShell 执行 `$env:WDN_RUN_ID = "ltown-2019-reproduction"` 可将同一实验的阶段文件和共享文件归到相同运行编号。`WDN_RUN_ROOT` 可将这套运行目录结构写到另一个位置。`WDN_DATA_ROOT` 可指向同结构的外部 `datasets/`，其中应有 `l_town/network_models`、`l_town/benchmark_observations` 与 `l_town/simulated_scenarios`。相对路径以仓库根解析。

检测缓存位于 `leak_detection/cache/`。`prepare` 和 `dhfc` 合并两年的漏量真值；`sfli` 与 `detect` 将两区检测结果写入 `leak_detection/results/leak_detection_<network>_<period>_<variant>_<zone>.pickle`，其中包含实际参数、起始/报警时间表和报警压力差。RFLOMA 定位评估读取这些统一结果及 `leak_localization/results/pipe_response_membership.pickle`（兼容旧名 `sensor_sort.pickle`）；历史 `detection_to_localization` 归档位于 `leak_detection/results/historical/`，仅供旧图表只读复现。

定位缓存位于 `leak_localization/cache/`。单漏压力差和漏量用于计算灵敏度，多漏压力差和漏量用于 SARLL 并发定位。详见[定位文件及重建方法](leak_localization/results/README.md)。

Git 忽略两阶段的缓存、实验数据，以及 `datasets/history/`、`leak_detection/history/`、`leak_localization/history/` 三个本地归档目录。安装和运行现行代码无需这些归档。复现早期实验时，需另行准备对应文件。

## 维护

[迁移与维护说明](documentation/reproducibility/迁移与维护说明.md)记录详细读写归属、历史结果位置和文件台账。[原目录盘点](documentation/reproducibility/原目录盘点.md)保留迁移前的盘点口径。
