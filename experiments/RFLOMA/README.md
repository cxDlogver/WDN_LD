# RFLOMA 论文实验

从仓库根目录启动 [experiment.ipynb](experiment.ipynb)，选择同一 Python 环境，重启内核并执行全部单元。第 1 至 6 节展示测量、泵响应、检测、定位与评价，第 7 至 9 节生成消融、迁移、单年对比、论文图表和验收结果。

## 环境

完整重训使用 Windows x64、MSVC C++ 编译工具和 Windows SDK。实测环境为 Python 3.9.13、NumPy 1.24.4、pandas 1.4.4、SciPy 1.9.1、Matplotlib 3.7.5、scikit-learn 1.3.2、Cython 0.29.32。绘图需要 Times New Roman 和宋体（SimSun）。

在 PowerShell 中使用下列命令。将 `RFLOMA_UCRT` 设为本机 Windows SDK 中对应文件的实际路径。程序验证该文件并在本地编译分裂准则扩展，无需替换系统 DLL。

```powershell
py -3.9 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[notebooks,reproduction]" -c experiments/RFLOMA/constraints.txt
$env:RFLOMA_UCRT = "D:\Windows Kits\10\Redist\10.0.22621.0\ucrt\DLLs\x64\ucrtbase.dll"
python -m jupyter lab experiments/RFLOMA/experiment.ipynb
```

UCRT 文件的 SHA-256 应为 `91d027417ff2301b7135e864a5df6693488f8412ff87040f4897e0e03bc2577b`。可用 `Get-FileHash $env:RFLOMA_UCRT` 核对。其他版本可能改变随机森林的分裂选择。命令行的 `--mse-backend sklearn` 仅供对比。

默认并发数为 4。内存有限时，在启动 Jupyter 前设置 `$env:RFLOMA_WORKERS = "1"`。请预留数 GB 空间以保存模型和测量缓存。首次运行需要读取大型工作簿和训练 6,600 棵树。

## 输入与计算范围

- [测量工作簿](../../datasets/l_town/simulated_scenarios/)含两年 Ideal、Real 有漏和无漏共八份年度测量、AB 和 C 两份泵校准测量，双漏专题另读 `strong_weak_leak_masking`。年度配置、管网文件及两年漏量真值见 [数据说明](../../datasets/README.md)。
- 复现起点为测量工作簿。使用固定的 [33 × 905 单管响应模板](data/pipe_response_membership.csv) 进行定位。完整运行重新训练全部 33 个泵响应模型，再计算压力差、报警、定位与得分。无需历史模型、修正压力或历史报警。重新进行水力仿真和离线构建模板属于独立任务。
- 两年 Ideal 基准与四组变体、Real 迁移及 2019 单年共七组。单年实验使用 Ideal 压力与 Real 几何。跨区事件按最早有效命中展示，计分按 AB 优先。事件表保留两区日期和计分日期，未命中事件保留空值。
- [框架图](data/SFLI_frame.pdf) 沿用原稿，其余数据图由代码生成。19 个共同事件中其他方法的结果来自[论文对照数据](data/comparison_methods.csv)。单年比较图的公开对照值沿用论文，RFLOMA 取本次得分。

## 输出与验收

默认每个新内核使用独立的 `runs/<运行编号>/`。显式设置 `WDN_RUN_ROOT` 时，同一根目录下的测量缓存、模型、定位文件和图件会共用，请为独立实验指定不同根目录。

| 相对于运行根目录 | 内容 |
| --- | --- |
| `experiments/figure/paper/` | 12 份原稿文件名的 PDF，数据图另存 PNG |
| `experiments/figure/teaching/` | 按讲解编号保存的图件 |
| `leak_detection/analysis_outputs/runs/<运行编号>/rfloma/` | 七组汇总、消融、迁移和 `paper/` 下的事件表 |
| `leak_detection/results/` 和 `leak_localization/results/` | 模型、压力、检测结果、单管响应模板与定位 CSV |

最后一节只在计算完成后读取[验收目标](reproduction_targets.json)与[逐项参考值](../../tests/fixtures/rfloma_reproduction/reference.json)。核对七组 TP、FP、事件总数、经济得分、736 条分区报警、709 个位置和 66 行论文事件。位置平面误差上限为 10⁻⁹ m，经济得分绝对容差为 10⁻⁶ 欧元。

只需计算与验收七组实验时，可在同一环境运行以下命令。图表由 Notebook 生成。

```powershell
$env:WDN_RUN_ID = "paper-" + (Get-Date -Format yyyyMMdd-HHmmss)
$env:WDN_RUN_ROOT = Join-Path $PWD "runs/$env:WDN_RUN_ID"
python -m wdn_ld.experiments reproduce --mse-backend paper
python -m wdn_ld.experiments verify-reproduction
```
