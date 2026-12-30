# 泄漏定位实验数据

RFLOMA 评估已检测到的告警位置，SARLL 在多漏仿真中估计并发漏点。两者读取不同的管段响应数据。Git 只跟踪本目录的说明，数据文件和单重心输出需在本地准备或生成。

## 如何选择文件

| 文件 | 当前数据结构 | 用途 |
| --- | --- | --- |
| `pipe_response_membership.pickle` | 33 个传感器 × 905 根管段 | [RFLOMA 单重心定位](../methods/single_centroid/centroid.py)把告警压力与各管段模板比较，计算候选管段及泄漏重心。旧名 `sensor_sort.pickle` 保留为只读兼容别名。 |
| `Sensitivity_Matrix.pickle` | 33 个传感器 × 905 根管段 | 根据单管渐进泄漏的平均压降归一化得到，供 SARLL 聚类、管段定位和多漏场景抽样使用。 |
| `sensor_max.pickle` | 33 项，以传感器编号为索引 | 记录每个传感器响应最强的管段，等于灵敏度矩阵逐行取最大值对应的列名。 |
| `pipe_clusters.csv` | 905 行，列为 `pipe_id`、`cluster` | 将管段映射到所属簇。 |
| `cluster_sensitivity_vectors.csv` | 31 个簇 × 33 个传感器，首列是簇编号 | 描述各簇的压力响应，与管段分簇表配套使用。 |
| `single_centroid_locations_AB.csv`、`single_centroid_locations_C.csv` 等 | 列为 `alarm_time`、`latest_leak_start_time`、`x_center`、`y_center` | 单重心算法的定位结果，基准文件为 AB、C 两区；其他场景的文件名带病例标记，例如 `single_centroid_locations_no_fuzzy_inference_AB.csv`；旧命名文件（如 `single_centroid_locations_no_fis_AB.csv`）仅作为历史兼容读取。 |

**两份 33 × 905 的矩阵用途不同。** `pipe_response_membership.pickle` 是 RFLOMA 模板。当前灵敏度脚本生成 `Sensitivity_Matrix.pickle` 和 `sensor_max.pickle`，没有生成该模板的步骤。复现 RFLOMA 时需单独准备模板，或使用离线 `build` 入口生成候选模板。读取这两份矩阵时应按传感器和管段编号对齐，不能按行列位置直接替换。

## 缓存和输出

[单漏样本](../../datasets/l_town/simulated_scenarios/single_leak/README.md)和[多漏样本](../../datasets/l_town/simulated_scenarios/multiple_leak/README.md)均与 `datasets/data_preprocessing/no_leak_dataset_2018.pickle` 的无漏压力按时间对齐。程序用无漏压力减去场景压力，另行保存该场景的漏量真值。汇总文件位于 `leak_localization/cache/`。

| 场景 | 压力差缓存 | 漏量缓存 | 读取入口 |
| --- | --- | --- | --- |
| 单漏 | `pipe_leak_pressures.pickle` | `pipe_leak_demands.pickle` | [sensitivity.py](../methods/sensitivity.py) |
| 多漏 | `multiple_leak_pressures.pickle` | `multiple_leak_demands.pickle` | [experiment.py](../../experiments/SARLL/experiment.py) |

每对缓存需来自同一目录。两份都缺失时，程序从相应仿真样本重建。若只剩一份，请先移走该文件或补齐同批缓存。若要完整复现，请确保对应场景目录包含完整的样本清单。

## 运行与复现

在仓库根目录按[项目说明](../../README.md#运行与复现)安装依赖。仅从可信来源加载 Pickle。

### RFLOMA 告警定位

准备[检测实验数据](../../leak_detection/results/README.md)、漏量真值和 `pipe_response_membership.pickle`。两步使用同一 `WDN_RUN_ID`，定位阶段从 `leak_detection/results/leak_detection_<network>_<period>_<variant>_{AB,C}.pickle` 的 `alarm_pressure_diff` 读取 AB 和 C 两区的告警压力。历史 `detection_to_localization` 归档仅供旧图表只读复现。

```powershell
python -m wdn_ld.leak_detection.methods sfli 2019
python -m wdn_ld.experiments localization-evaluation 2019
python -m wdn_ld.experiments run baseline
```

单重心算法的四列定位结果直接写入本目录，例如 `single_centroid_locations_AB.csv` 和 `single_centroid_locations_C.csv`，这是正式定位结果链路。`localization-evaluation` 仍生成旧的定位明细保存在 `leak_localization/analysis_outputs/runs/<run_id>/rfloma/`，仅供历史报表和 Notebook 兼容使用；正式评价读取四列位置表。需要从已有 CSV 重评时使用 `python -m wdn_ld.experiments report --from-csv <位置目录> --case baseline`，从旧明细重评时使用 `report --from-localization`。

从单漏测量离线构建候选模板：

```powershell
python -m wdn_ld.experiments.RFLOMA.offline.reproduce_pipe_response_membership build --run-id current-models
```

旧命令 `python -m wdn_ld.experiments.RFLOMA.reproduce_pipe_response_membership build --run-id current-models` 仍会转发到同一实现。

### SARLL 并发泄漏定位

从单漏缓存或完整的单漏仿真开始，依次生成灵敏度与最大响应管段、两张[聚类表](../methods/multi_centroid/sarll/clustering.py)，最后用多漏缓存或完整的多漏仿真执行定位。若已备齐匹配的矩阵和两张聚类表，可直接执行最后一条。

```powershell
python -m wdn_ld.leak_localization.methods.sensitivity
python -m wdn_ld.leak_localization.methods.multi_centroid.sarll.clustering
python -m wdn_ld.experiments sarll --lambda 0.05 --min-leaks 1
```

[路径解析](../../paths.py)先查 `WDN_RUN_ROOT` 下的新结果目录，再查旧兼容目录和仓库内对应目录。默认输出根为仓库根。同一输出根下各运行编号共用模板、矩阵和单重心结果文件，重建时会更新同名文件。需要保留现有结果时，请先设置不同的 `WDN_RUN_ROOT`。仿真样本按当前运行编号优先查找，详见[输出与读取](../../datasets/README.md#输出与读取)。

定位明细写入 `leak_localization/analysis_outputs/runs/<run_id>/`，其中 `rfloma/` 保存两区旧版定位明细，`sarll/` 保存各档参数的实验输出。检测评分写入 `leak_detection/analysis_outputs/runs/<run_id>/rfloma/`。
