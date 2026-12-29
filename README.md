# 数字图像处理课程实践 · 文档图像二值化

本项目仅用于小组内成员学习交流。

本项目用 DIBCO 2017 文档图像比较 Otsu 全局阈值与 Sauvola 局部阈值，已完成两轮共 35 组参数实验。2019 年跨年验证尚未完成。

## 只查结果

无需安装 Python。报告和 Poster 可以从 [Sauvola 两轮实验分析与最终选参](非正式记录文档/sauvola两轮实验汇总/Sauvola两轮实验分析与最终选参.md) 开始。当前选用的 Sauvola 对照参数为窗口 47×47、k = 0.20、R = 128。以下表格对应 **2017 年、未做后处理** 的实验。

| 资料 | 用途 |
| --- | --- |
| [Otsu 阶段分析](非正式记录文档/otsu阶段结果分析/Otsu阶段结果分析.md) | 灰度分布、阈值与典型错误 |
| [Sauvola 单组实验](非正式记录文档/sauvola阶段结果分析/Sauvola单组结果分析与多组测试设想.md) | 理解局部均值、标准差与阈值 |
| [35 组均值表](非正式记录文档/sauvola两轮实验汇总/data/grid_mean_metrics.csv) | 按窗口和 k 比较五项指标 |
| [700 条逐图记录](非正式记录文档/sauvola两轮实验汇总/data/grid_metrics.csv) | 按图号和参数复核结果 |
| [个人记录](非正式记录文档/个人记录.md) | 过程笔记，可能包含阶段性结论 |

图版和数据与文档使用相对路径。请保留整个目录结构。首轮 25 组已经包含在 35 组中，统计时不要再次拼接。

## 首次使用

以下命令适用于 Windows PowerShell。公开仓库可直接克隆，无需邀请。安装 [Git](https://git-scm.com/downloads/win) 与 [uv](https://docs.astral.sh/uv/getting-started/installation/)。如果已安装 Git，可用下列命令安装 uv，安装后重开终端。

```powershell
winget install --id=astral-sh.uv -e
```

在仓库页面选 **Code → HTTPS**，复制地址。进入准备存放项目的父目录，运行下面的命令，在提示处粘贴地址。建议使用不含中文的简短本地路径，便于 OpenCV 读写。

```powershell
$repo = Read-Host "粘贴仓库的 HTTPS 地址"
git clone $repo finaltask
Set-Location .\finaltask
uv sync --locked
```

已克隆的成员从项目根目录执行后续命令即可。uv 会按 `.python-version` 选择 Python 3.11，并按 `uv.lock` 建立本地 `.venv`。不需要手动激活环境。若已有自己安装了额外工具的环境，可用 `uv sync --locked --inexact` 保留额外包。

先检查环境和数据。正常情况下应看到 Python 3.11、库版本和 20 对图像。

```powershell
uv run --locked python -B -c "import sys, cv2, numpy, pandas, matplotlib; sys.path.insert(0, 'src'); import master as m; print(sys.version, cv2.__version__, numpy.__version__, pandas.__version__, matplotlib.__version__); m.load_data(); print('Image pairs:', len(m.image_ids))"
```

## 复现实验

**首次克隆请从下面的命令开始。** 当前 `src/master.py` 的 `main()` 是补测入口，只计算 55、63 两个窗口，并读取旧的 25 组结果。新克隆没有 `results/`，直接执行该入口会因旧文件缺失而中断。下面的命令直接调用项目已有函数，不用改源文件。

所有命令都在包含 `pyproject.toml` 的项目根目录执行。每次重跑会覆盖本地同名输出，需要保留的结果请先另存。使用 `-B` 避免改写随仓库分发的 Python 字节码缓存。

### 1. 复现 Otsu 与灰度分布

```powershell
uv run --locked python -B -c "import sys; sys.path.insert(0, 'src'); import master as m; m.load_data(); m.initial_hist_view(); t, v = m.otsu_exper(); m.otsu_view(t, v); m.eval_exper(m.ROOT / 'results' / 'otsu', method='otsu')"
```

### 2. 只复现选定的一组 Sauvola

```powershell
uv run --locked python -B -c "import sys; sys.path.insert(0, 'src'); import master as m; m.load_data(); out = m.sauvola_exper(47, 0.20, R=128, save_local_statistics=False); m.sauvola_view(out, draw_local_statistics=False); m.eval_exper(out, method='sauvola')"
```

输出目录为 `results/sauvola/w47_k0.2_R128/`。核对 `mean_metrics.csv` 时，平均 F 约为 0.825009，PSNR 约为 15.215 dB，DRD 约为 7.098。若需初始配置的局部统计图，把参数改成 31、0.20，并将保存和绘图两个开关都设为 `True`。

### 3. 从空结果目录复现全部 35 组

这一步可以独立运行。会处理 700 个图像与参数组合，耗时较长。只查数据的成员可以直接下载上面的两份 CSV。

```powershell
uv run --locked python -B -c "import sys; sys.path.insert(0, 'src'); import master as m; m.load_data(); m.sauvola_grid_exper()"
```

检查本地 `results/sauvola/grid_metrics.csv`（700 行）与 `grid_mean_metrics.csv`（35 行），行数均不含表头。只有本地已经保留其余各组独立 CSV 时，才使用 `run_w_sizes=[55, 63]` 补测或 `run_w_sizes=[]` 仅汇总。

## 更新已有副本

在项目根目录运行以下命令。如在本地改过跟踪文件，请先保存改动。

```powershell
git pull --ff-only
uv sync --locked
```

`src/` 存放实验代码，`data/2017/` 已含展开的 Dataset 和 GT，`data/2019/` 存放原始压缩包。根目录的 `.venv/` 和 `results/` 只在本机保留，拉取代码不会自动刷新本地实验输出。引用数据时可用 `git rev-parse --short HEAD` 记下版本。课程材料、论文、数据和个人记录仅供组内学习，转发前请确认相应使用条件。
