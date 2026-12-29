# 数字图像处理课程实践 · 文档图像二值化

本项目用于小组学习和复现实验。已在 DIBCO 2017 的 20 张文档图像上完成 Otsu 基线、Sauvola 35 组和 Wolf 56 组参数实验。**当前结果均未做后处理。统一后处理和 DIBCO 2019 跨年测试尚未完成。**

- 查结果请先看 [Wolf 网格实验观察与选参](非正式记录文档/Wolf多组实验分析/Wolf网格实验观察与选参.md)，包含全部 56 组的 F 表、20 页对照和典型误差图，无需安装 Python。
- 复现一组可直接运行下方的单组命令。**直接运行 `src/master.py` 会进入 Wolf 的 56 组网格实验**，首次运行耗时较长。

## 当前结果

每种局部阈值方法分别按 20 页平均 F-measure 选参。下表所有指标均来自该行的同一组参数，先逐页计算再等权平均。CSV 中精确率、召回率和 F 以 0 到 1 的小数记录。

| 方法 | 参数 | 精确率 ↑ | 召回率 ↑ | F ↑ | PSNR ↑（dB） | DRD ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Otsu | 每页自动选阈值 | 71.02% | 93.12% | 77.736% | 13.847 | 15.529 |
| Sauvola | w = 47，k = 0.20，R = 128 | 83.81% | 84.09% | 82.501% | 15.215 | 7.098 |
| Wolf | w = 31，k = 0.35 | 85.20% | 85.79% | **84.397%** | 15.709 | 6.182 |

Wolf 沿用 Sauvola 的窗口和 k 时，平均 F 只有 79.597%。独立选参后，Wolf 的平均 F 比优选 Sauvola 高 1.896 个百分点，17 页提高，1、5、9 号下降。以上是调参集表现，跨年效果仍需独立验证。

| 查阅内容 | 分析与图版 | 均值 | 逐页数据 |
| --- | --- | --- | --- |
| Otsu、灰度分布 | [Otsu 阶段分析](非正式记录文档/otsu阶段结果分析/Otsu阶段结果分析.md) | [基线](非正式记录文档/Wolf多组实验分析/data/Otsu/mean_metrics.csv) | [20 行](非正式记录文档/Wolf多组实验分析/data/Otsu/metric_records.csv) |
| Sauvola | [单组](非正式记录文档/sauvola阶段结果分析/Sauvola单组结果分析与多组测试设想.md) · [两轮选参](非正式记录文档/sauvola两轮实验汇总/Sauvola两轮实验分析与最终选参.md) | [35 组](非正式记录文档/Wolf多组实验分析/data/Sauvola/grid_mean_metrics.csv) | [700 行](非正式记录文档/Wolf多组实验分析/data/Sauvola/grid_metrics.csv) |
| Wolf | [同参数对照](非正式记录文档/Wolf单组实验与网格计划/Wolf单组实验观察与分析.md) · [正式选参](非正式记录文档/Wolf多组实验分析/Wolf网格实验观察与选参.md) | [56 组](非正式记录文档/Wolf多组实验分析/data/Wolf/grid_mean_metrics.csv) | [1,120 行](非正式记录文档/Wolf多组实验分析/data/Wolf/grid_metrics.csv) |

[选型讨论](非正式记录文档/改进方案选择与Wolf实验计划.md)、[网格计划](非正式记录文档/Wolf单组实验与网格计划/Wolf多组实验计划.md)、[透印与后处理讨论](非正式记录文档/Wolf对透印的影响与统一后处理讨论.md) 和 [个人记录](非正式记录文档/个人记录.md) 保留了各阶段的思路。统计时直接使用正式汇总表，Sauvola 首轮 25 组和 Wolf 初始单组都已包含在各自总表中。

要离线分享本轮结果，可复制整个 [Wolf 多组实验分析目录](非正式记录文档/Wolf多组实验分析)，保留其中的 `data/` 和 `figures/`。组内笔记用于复核与讨论，引用数据请核对原始 CSV。

## 首次使用

以下命令适用于 Windows PowerShell。先安装 [Git](https://git-scm.com/downloads/win) 和 [uv](https://docs.astral.sh/uv/getting-started/installation/)。也可用 `winget install --id=astral-sh.uv -e` 安装 uv，安装后重开终端。

进入准备存放项目的父目录。建议使用简短的英文路径，便于 OpenCV 读写。

```powershell
git clone https://github.com/licafard/dibco-document-binarization-course-project.git finaltask
Set-Location .\finaltask
uv sync --locked
```

uv 按 `.python-version` 选择 Python 3.11，按 `uv.lock` 建立本地 `.venv`，无需手动激活。若要保留环境中自行安装的额外包，可以使用 `uv sync --locked --inexact`。

在含有 `pyproject.toml` 的项目根目录运行以下检查。应看到 Python 和依赖版本，以及 `Image pairs: 20`。

```powershell
uv run --locked python -B -c "import sys, cv2, numpy, pandas, matplotlib; sys.path.insert(0, 'src'); import master as m; print(sys.version, cv2.__version__, numpy.__version__, pandas.__version__, matplotlib.__version__); print('Image pairs:', len(m.dsi.get_image_pairs_path(m.TRAIN_DATA_DIR)))"
```

## 按需复现

以下各段命令均可独立运行，无需修改源代码。单组命令会覆盖同名输出，需保留的版本请先另存。`results/` 为本地输出，和仓库中供查阅的 `非正式记录文档/` 分开。程序不会从笔记目录加载实验结果。

### 1. 只复现优选 Wolf

```powershell
uv run --locked python -B -c "import sys; sys.path.insert(0, 'src'); import master as m; m.load_data(); out = m.wolf_exper(31, 0.35, save_local_statistics=False); m.wolf_view(out, draw_local_statistics=False); m.eval_exper(out, method='wolf')"
```

输出目录为 `results/wolf/w31_k0.35/`。查看 `mean_metrics.csv`，平均 F 约为 0.843969。要复现初始同参数对照，将 `31, 0.35` 改为 `47, 0.20`。若要另存局部均值、标准差和阈值矩阵及图版，将两个开关都设为 `True`。

### 2. 只复现优选 Sauvola

```powershell
uv run --locked python -B -c "import sys; sys.path.insert(0, 'src'); import master as m; m.load_data(); out = m.sauvola_exper(47, 0.20, R=128, save_local_statistics=False); m.sauvola_view(out, draw_local_statistics=False); m.eval_exper(out, method='sauvola')"
```

输出目录为 `results/sauvola/w47_k0.2_R128/`，平均 F 约为 0.825009。原始单组实验使用窗口 31、k = 0.20、R = 128。

### 3. 复现灰度分布与 Otsu

```powershell
uv run --locked python -B -c "import sys; sys.path.insert(0, 'src'); import master as m; m.load_data(); m.initial_hist_view(); t, v = m.otsu_exper(); m.otsu_view(t, v); m.eval_exper(m.ROOT / 'results' / 'otsu', method='otsu')"
```

直方图和灰度图保存在 `results/initialization/`，基线结果保存在 `results/otsu/`，平均 F 约为 0.777358。

### 4. 复现 Wolf 全部 56 组（当前默认入口）

```powershell
uv run --locked python -B src/master.py
```

窗口取 15、23、31、39、47、55、63，k 从 0.15 到 0.50，步长 0.05。首次从空目录运行需计算 56 组。完成后检查 `results/wolf/grid_metrics.csv`（1,120 行）和 `results/wolf/grid_mean_metrics.csv`（56 行）。行数均不含表头。

- `RUN` 表示实际运行，`LOAD` 表示读取已有组。若此前只完成了初始组（47，0.20），预期为 `RUN=55, LOAD=1`。若 56 组均已存在，程序会读取各组并重新生成总表。
- [调度函数](src/master.py) 根据各组的 `records.csv`、`metric_records.csv`、`mean_metrics.csv` 和 20 张二值图是否存在决定跳过。此判断不检查算法版本、文件损坏、三联图或误差图缺失。中断后若某组输出异常，先把对应的参数目录移到 `results/wolf/` 之外备份，再重跑。算法或数据改变时建议使用干净的结果目录。

### 5. 复现 Sauvola 全部 35 组

```powershell
uv run --locked python -B -c "import sys; sys.path.insert(0, 'src'); import master as m; m.load_data(); m.sauvola_grid_exper()"
```

窗口与 Wolf 相同，k 从 0.10 到 0.30，步长 0.05，R = 128。默认重算全部 35 组，生成 `results/sauvola/grid_metrics.csv`（700 行）和 `results/sauvola/grid_mean_metrics.csv`（35 行）。只有本地已保留其余各组独立指标表时，才使用 `run_w_sizes=[55, 63]` 补测或 `run_w_sizes=[]` 仅汇总。

## 更新已有副本

在项目根目录运行以下命令。如在本地改过跟踪文件，请先保存改动。

```powershell
git pull --ff-only
uv sync --locked
```

`src/` 存放实验代码，`data/2017/` 已含展开的 Dataset 和 GT，`data/2019/` 存放原始压缩包。根目录的 `.venv/` 和 `results/` 只在本机保留，拉取代码不会自动刷新本地实验输出。引用数据时可用 `git rev-parse --short HEAD` 记下版本。课程材料、论文、数据和个人记录仅供组内学习，转发前请确认相应使用条件。
