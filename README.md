# 数字图像处理课程实践 · 文档图像二值化

本项目在 DIBCO 2017 的 20 页文档上比较 Otsu、Sauvola 和 Wolf，完成阈值选参、统一后处理及逐页评价。**DIBCO 2017 用于选参，DIBCO 2019 跨年测试尚未完成。**

- **首次克隆**　仓库不包含 `results/`。先安装环境，再按下方“从原图复现最终结果”运行，无需重新搜索参数。
- **本机已有六组评价记录**　可直接运行 `uv run --locked python -B src/master.py` 更新最终汇总。[当前入口](src/master.py) 会读图、更新直方图数据，并读取已有 CSV，不会自动补做缺失的实验。

## DIBCO 2017 最终结果

| 方法 | 二值化参数 | 处理前 F | 处理后 F | ΔF（百分点） | 处理后 PSNR（dB）↑ | 处理后 DRD ↓ |
|---|---|---:|---:|---:|---:|---:|
| Otsu | 逐页自动选阈值 | 77.736% | 78.358% | +0.622 | 14.120 | 15.039 |
| Sauvola | w=47，k=0.20，R=128 | 82.501% | 82.904% | +0.403 | 15.585 | 6.430 |
| Wolf | w=31，k=0.35 | 84.397% | **84.899%** | +0.502 | **16.067** | **5.571** |

三种方法使用相同的[后处理](src/postprocess.py)。先按 8 连通删除面积**严格小于 37 像素**的前景块，再对文字前景做一次 3×3 十字核闭运算（`cross3`）。每项指标先逐页计算，再对 20 页等权平均。ΔF 用未舍入的处理后均值减去处理前均值，再乘 100。

在同时包含过滤和闭运算的 32 种方案中，所选顺序和参数的三种算法平均 F 最高（82.053%）。同参数先闭运算再过滤为 81.913%，仅过滤 37 为 82.158%。闭运算能补回部分断笔，也会增加误检。17 号浅字的细碎笔画容易被面积过滤误删，20 号的背景误检则明显减少。

## 环境与数据

以下命令在 Windows PowerShell 中执行。先安装 [Git](https://git-scm.com/downloads/win) 和 [uv](https://docs.astral.sh/uv/getting-started/installation/)。建议使用简短的英文路径，便于 OpenCV 读写图像。

```powershell
git clone https://github.com/licafard/dibco-document-binarization-course-project.git finaltask
Set-Location .\finaltask
uv sync --locked
```

已有副本可先保存本地修改，再在仓库根目录运行 `git pull --ff-only` 和 `uv sync --locked`。项目使用 Python 3.11，依赖版本见 [pyproject.toml](pyproject.toml) 和 [uv.lock](uv.lock)。以下命令均从含有 `pyproject.toml` 的根目录运行。

[数据读取](src/datasetInit.py) 按图号匹配 `data/2017/Dataset/{id}.bmp` 和 `data/2017/GT/{id}_gt.bmp`，仓库中已展开。运行以下检查应输出 `20`。2019 年的压缩包不参与当前流程。

```powershell
uv run --locked python -B -c "import sys; sys.path.insert(0, 'src'); import master as m; print(len(m.dsi.get_image_pairs_path(m.TRAIN_DATA_DIR)))"
```

## 从原图复现最终结果

整段复制到 PowerShell 执行。命令只运行选定参数，生成处理前后的二值图、误差图、评价记录和四份最终汇总表。逐像素计算 DRD 需要一些时间。重复运行会覆盖同名结果，需要保留旧版时请先备份。

```powershell
@'
import sys
sys.path.insert(0, "src")
import master as m

m.load_data()
m.otsu_exper()
m.sauvola_exper(47, 0.20, R=128, save_local_statistics=False)
m.wolf_exper(31, 0.35, save_local_statistics=False)

for method, raw_dir in m.RAW_RESULT_DIRS.items():
    m.eval_exper(raw_dir, method)
    m.remove_small_components_exper(method, min_area=37, connectivity_type=8)
    final_dir = m.area_then_closing_exper(method, "cross3", min_area=37)
    m.eval_exper(final_dir, method)

m.final_2017_summary()
'@ | uv run --locked python -B -
```

看到 `FINAL_2017_SUMMARY OK` 后，可查看最终均值和变化量。

```powershell
Import-Csv .\results\final_2017\mean_metrics.csv | Format-Table
Import-Csv .\results\final_2017\mean_delta_metrics.csv | Format-Table
```

### 结果文件

| `results/final_2017/` 下的文件 | 行数 × 列数 | 内容 |
|---|---:|---|
| `metric_records.csv` | 120 × 12 | 3 种算法 × 2 个阶段 × 20 页的混淆矩阵与指标 |
| `mean_metrics.csv` | 6 × 7 | 每种算法处理前（raw）与处理后（final）的五项均值 |
| `delta_records.csv` | 60 × 23 | 按算法、图号配对的前后数值与 7 项差值 |
| `mean_delta_metrics.csv` | 3 × 8 | 每种算法的 FP、FN 累计变化和五项评价指标平均变化 |

行数不含表头。最终表的差值均为 `final - raw`。Precision、Recall、F-measure 及其差值在 CSV 中保留小数。PSNR 用 dB 表示，DRD 越小越好。[评价实现](src/metrics.py) 将黑色像素视为文字。误差图中红色为误检，蓝色为漏检，黑色为正确检出的文字，白色为正确识别的背景。

### 已有实验结果时仅更新汇总

默认入口需要下列六个目录各自的 `metric_records.csv`。每份应有 20 个图号，以下路径均相对于 `results/`。

| 方法 | raw | final |
|---|---|---|
| Otsu | `otsu/` | `postprocess/area_then_closing/otsu/cross3/area37/` |
| Sauvola | `sauvola/w47_k0.2_R128/` | `postprocess/area_then_closing/sauvola/cross3/area37/` |
| Wolf | `wolf/w31_k0.35/` | `postprocess/area_then_closing/wolf/cross3/area37/` |

```powershell
uv run --locked python -B src/master.py
```

若提示缺少 `metric_records.csv`，请先执行“从原图复现最终结果”。各组的二值图在 `image/`，误差图在 `errormap/`。更新代码不会自动刷新本机的 `results/`。

## 可选实验

### 灰度分布、阈值图与单组结果

以下三条命令可分别执行。第一条生成灰度分布、Otsu 阈值及对比图。后两条复现选定的 Sauvola 与 Wolf，关闭中间矩阵保存。要查看局部均值、标准差、阈值矩阵及对应图版，将同一条命令中的两个 `False` 都改为 `True`。

```powershell
uv run --locked python -B -c "import sys; sys.path.insert(0, 'src'); import master as m; m.load_data(); m.initial_hist_view(); t, v = m.otsu_exper(); m.otsu_view(t, v); m.eval_exper(m.RAW_RESULT_DIRS['otsu'], 'otsu')"

uv run --locked python -B -c "import sys; sys.path.insert(0, 'src'); import master as m; m.load_data(); out = m.sauvola_exper(47, 0.20, R=128, save_local_statistics=False); m.sauvola_view(out, draw_local_statistics=False); m.eval_exper(out, 'sauvola')"

uv run --locked python -B -c "import sys; sys.path.insert(0, 'src'); import master as m; m.load_data(); out = m.wolf_exper(31, 0.35, save_local_statistics=False); m.wolf_view(out, draw_local_statistics=False); m.eval_exper(out, 'wolf')"
```

### 局部阈值参数搜索

两种方法的窗口边长均为 15、23、31、39、47、55、63。Sauvola 取 R=128，k 从 0.10 到 0.30。Wolf 的 k 从 0.15 到 0.50。步长均为 0.05，各自按 20 页平均 F 选参。

```powershell
uv run --locked python -B -c "import sys; sys.path.insert(0, 'src'); import master as m; m.load_data(); m.sauvola_grid_exper()"
uv run --locked python -B -c "import sys; sys.path.insert(0, 'src'); import master as m; m.load_data(); m.wolf_grid_exper()"
```

- `results/sauvola/` 下的 `grid_metrics.csv` 和 `grid_mean_metrics.csv` 分别有 700 行和 35 行。默认重算全部 35 组。其余参数组已完整时，可用 `run_w_sizes=[55, 63]` 补测，或用 `run_w_sizes=[]` 只汇总。
- `results/wolf/` 下的同名表分别有 1,120 行和 56 行。已有完整组会复用。若要单独复现 Wolf 与 Sauvola 同窗口、同 k 的对照，将上面的 Wolf 单组命令改为 `m.wolf_exper(47, 0.20, save_local_statistics=False)`。

### 后处理参数与顺序对比

先完成三种方法的原始二值化及评价。按以下顺序运行，最后一步需要前三步产生的汇总表。该流程用于复查全部候选，耗时和磁盘占用均高于只跑选定参数。

```powershell
@'
import sys
sys.path.insert(0, "src")
import master as m

m.load_data()
m.remove_small_components_grid_exper()
m.repair_broken_strokes_grid_exper()
m.closing_then_area_grid_exper()
m.area_then_closing_grid_exper()
m.final_2017_summary()
'@ | uv run --locked python -B -
```

| `results/postprocess/` 下的实验 | 参数范围 | 逐页记录数 |
|---|---|---:|
| `remove_small_components/` | 面积 1（原始）、2、5、10、17、26、37、50 | 480 |
| `repair_broken_strokes/` | 原始、cross3、rect3、cross5、rect5 | 300 |
| `closing_then_area/` | 先闭运算再过滤，4 种核 × 面积 5、10、17、37 | 960 |
| `area_then_closing/` | 先过滤再闭运算，同样 16 组参数 | 960 |

每个分支的 `grid_metrics.csv` 保存逐页数据，`grid_mean_metrics.csv` 保存分算法均值。两个联合分支的 `joint_mean_metrics.csv` 各有 16 行。比较顺序时，读取 `area_then_closing/grid_metrics.csv` 中的 `delta_f_measure_closing_then_area`，正值表示同参数下先过滤的 F 更高。

Wolf 和后处理网格日志中，`RUN` 表示重新计算，`LOAD` 表示复用已有组。程序按关键 CSV 和二值图的存在情况判断是否跳过，不校验算法版本、文件损坏或误差图缺失。更换算法或输入数据后，建议先备份旧结果，在干净的输出目录中重新计算。
