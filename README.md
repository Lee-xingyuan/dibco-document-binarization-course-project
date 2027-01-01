# 数字图像处理课程实践 · 文档图像二值化

项目比较 Otsu、Sauvola、Wolf 和 SauvolaNet 四种文档二值化方法。前三种方法在 DIBCO 2017 的 20 页上选参，SauvolaNet 使用其中 16 页训练、4 页验证。四种方法均在 DIBCO 2019 的同一批 20 页上测试，使用统一的后处理和评价指标。

**查看数据或制作图版可以直接打开 [实验结果索引](results/README.md)，无需安装 Python 或运行脚本。** 仓库保留正式实验的指标 CSV、选定参数的二值图与误差图，以及灰度分布、阈值和局部统计图。完整重跑会覆盖同名结果。现场改参数可用 [demo.ipynb](demo.ipynb)，[演示步骤](#demo)中的输出单独保存。

| 需要的材料 | 直接打开 |
|---|---|
| 两年图像尺寸、GT 文字特征、灰度分布与 Wolf 统计量 | [40 页明细](results/page_features/page_features.csv) · [分组均值](results/page_features/group_mean_features.csv) · [字段定义](results/README.md#page-features) |
| 2017 年后处理前后变化 | [逐页记录](results/final_2017/metric_records.csv) · [均值](results/final_2017/mean_metrics.csv) · [平均变化](results/final_2017/mean_delta_metrics.csv) |
| 2019 年三种传统方法的分组结果 | [逐页记录](results/test2019/metric_records.csv) · [分组均值](results/test2019/mean_metrics.csv) |
| 2017 与 2019 的传统方法对比 | [跨年均值](results/cross_year/mean_metrics.csv) · [跨年差值](results/cross_year/delta_metrics.csv) |
| 参数选择与后处理实验 | [Sauvola 35 组](results/sauvola/grid_mean_metrics.csv) · [Wolf 56 组](results/wolf/grid_mean_metrics.csv) · [后处理各分支](results/postprocess/) |
| 传统方法的平均单页耗时 | [2017 年 221 组](results/timing/timing_2017_summary.csv) · [2019 年分组与 Overall](results/timing/timing_2019_summary.csv) · [计时范围和筛选方法](results/README.md#timing) |
| SauvolaNet 的 2019 年测试 | [原始预测](SauvolaNet/output/full_train_20261231_143641_759980/raw/mean_metrics.csv) · [统一后处理](SauvolaNet/output/full_train_20261231_143641_759980/test2019/mean_metrics.csv) · [七联图](SauvolaNet/output/full_train_20261231_143641_759980/test2019/sauvolanet/vis/) |

SauvolaNet 的 [实验说明](SauvolaNet/README.md) 包含训练配置、结果目录和可学习参数分析。可打开 [Notebook](SauvolaNet/notebook/SauvolaNet.ipynb) 查看训练过程和末尾的参数分析。传统方法和网络各自保存结果，便于单独复现。

## 主要结果

### DIBCO 2017 传统方法选参与后处理

| 方法 | 二值化参数 | 处理前 F | 处理后 F | ΔF（百分点） | 处理后 PSNR（dB）↑ | 处理后 DRD ↓ |
|---|---|---:|---:|---:|---:|---:|
| Otsu | 逐页自动选阈值 | 77.736% | 78.358% | +0.622 | 14.120 | 15.039 |
| Sauvola | w=47，k=0.20，R=128 | 82.501% | 82.904% | +0.403 | 15.585 | 6.430 |
| Wolf | w=31，k=0.35 | 84.397% | **84.899%** | +0.502 | **16.067** | **5.571** |

三种方法使用相同的[后处理](src/postprocess.py)。先按 8 连通删除面积**严格小于 37 像素**的前景块，再对文字前景做一次 3×3 十字核闭运算（`cross3`）。每项指标先逐页计算，再对 20 页等权平均。ΔF 用未舍入的处理后均值减去处理前均值，再乘 100。

在同时包含过滤和闭运算的 32 种方案中，所选顺序和参数的三种算法平均 F 最高（82.053%）。同参数先闭运算再过滤为 81.913%，仅过滤 37 为 82.158%。闭运算能补回部分断笔，也会增加误检。17 号浅字的细碎笔画容易被面积过滤误删，20 号的背景误检则明显减少。

### DIBCO 2019 统一后处理后的四种方法

| 方法 | Track A 平均 F | Track B 平均 F | Overall 平均 F | Overall PSNR（dB）↑ | Overall DRD ↓ | 跨年 ΔF（百分点） |
|---|---:|---:|---:|---:|---:|---:|
| Otsu | **66.175%** | 22.700% | 44.437% | 8.476 | 111.693 | −33.920 |
| Sauvola | 64.887% | 58.757% | 61.822% | 12.426 | 21.718 | −21.082 |
| Wolf | 64.788% | **61.625%** | **63.207%** | **12.825** | **17.695** | −21.692 |
| [SauvolaNet](SauvolaNet/README.md) | 64.998% | 57.219% | 61.108% | 12.350 | 20.636 | — |

表中 F 为前景 F1（FM）。A、B 各 10 页，Overall 对 20 页等权平均。传统方法的跨年 ΔF 为 2019 Overall 减 2017 final。SauvolaNet 的 2017 年验证仅覆盖 4 页，故不计算这项跨年差值。两个年份的同号图片是不同文档。

SauvolaNet 采用第 10 轮的最佳验证权重。统一后处理后，它在 8 页上取得四种方法中最高的 F，20 页平均 F 比 Wolf 低 2.098 个百分点。

Wolf 在 B 组比 Sauvola 高 2.868 个百分点，在 A 组低 0.099 个百分点。B 组的 [17 号误差图](results/test2019/wolf/errormap/DIBCO2019_trackB_wolf_errormap_017.png)显示纸草纹理误检减少，[11 号误差图](results/test2019/wolf/errormap/DIBCO2019_trackB_wolf_errormap_011.png)则显示了浅色文字的漏检。可在[结果索引](results/README.md)中并排查找三种方法的同页结果。

### 三种传统方法的单页耗时

下表为固定参数、先过滤 37 再做 cross3 闭运算的平均总耗时，单位为毫秒。每页每组配置只测一次，读图、灰度化、评价、绘图和保存均在计时区间外。

| 方法 | 2017（20 页） | 2019 A（10 页） | 2019 B（10 页） | 2019 Overall（20 页） |
|---|---:|---:|---:|---:|
| Otsu | 45.47 | 10.25 | 103.69 | 56.97 |
| Sauvola | 146.01 | 33.10 | 363.74 | 198.42 |
| Wolf | 146.64 | 32.82 | 365.57 | 199.19 |

Track B 的平均像素数约为 A 的 9.39 倍。Otsu 平均耗时最短，Wolf 在 2019 Overall 上的 F 最高。Wolf 和 Sauvola 的 Overall 耗时相差不到 1 毫秒，单次测量不足以判断两者的稳定速度排名。SauvolaNet 的[单独计时](SauvolaNet/README.md)只覆盖整图推理，未计入统一后处理。

## 获取项目

首次获取可在 Windows PowerShell 中执行以下命令。使用简短的英文目录有助于 OpenCV 读写图片。

```powershell
git clone https://github.com/licafard/dibco-document-binarization-course-project.git finaltask
Set-Location .\finaltask
```

已有副本可先运行 `git status`。旧版本曾忽略整个 `results/`，如果本机已有需要保留的运行结果，请先把它们备份到仓库外，再执行 `git pull --ff-only`。更新后可以直接查阅 CSV 和 PNG。

### 传统方法的复现环境

SauvolaNet 使用独立的 PyTorch 环境。只跑网络时，按 [SauvolaNet 运行步骤](SauvolaNet/README.md) 操作即可。

使用 Python 3.11 和 [uv](https://docs.astral.sh/uv/getting-started/installation/)。依赖版本见 [pyproject.toml](pyproject.toml) 和 [uv.lock](uv.lock)。下面的命令均在项目根目录执行。

```powershell
uv sync --locked
uv run --locked python -B -c "import sys; sys.path.insert(0, 'src'); import master as m, test2019 as t; print(len(m.dsi.get_image_pairs_path(m.TRAIN_DATA_DIR)), len(t.get_test_pairs()))"
```

第二条命令应输出 `20 20`。仓库已包含解压好的图像和 GT，无需另行解压。[读取函数](src/datasetInit.py) 按数字编号匹配以下路径。

| 数据 | 原图 | GT |
|---|---|---|
| 2017，1～20 号 | `data/2017/Dataset/{id}.bmp` | `data/2017/GT/{id}_gt.bmp` |
| 2019，A 组 1～10 号、B 组 11～20 号 | `data/2019/trackA/Dataset/{id}.bmp` 或 `trackB` 下同名目录 | 对应 Track 的 `GT/{id}.bmp` |

<a id="demo"></a>

## 现场调参演示

1. 在项目根目录完成上面的 `uv sync --locked`。演示还需要 Jupyter 内核，若当前环境缺少内核，执行 `uv pip install --python .venv ipykernel`。
2. 在 VS Code 中打开项目根目录和 [demo.ipynb](demo.ipynb)，选择项目 `.venv` 的 Python 3.11 内核，首次点击“全部运行”。无需先运行 `master.py` 或 `test2019.py`。
3. 之后只改“现场调参区”，按 **Shift+Enter** 即可重新计算。每次运行一种方法和一组参数。

| 参数 | 用法 |
|---|---|
| `YEAR`、`IMAGE_IDS` | 年份选 2017 或 2019。单页用 `[3]`，多页用 `[17,4,20]`，全部用 `range(1,21)`。编号限 1～20，按填写顺序处理，不可重复 |
| `METHOD` | `"otsu"` 自动定阈值，`"sauvola"` 和 `"wolf"` 分别读取 `SAUVOLA_CONFIG` 和 `WOLF_CONFIG`。窗口边长取不小于 3 的奇数 |
| `STEPS` | `[]` 只看原始二值图。可单独运行 `["area"]` 或 `["closing"]`，也可用 `["area","closing"]` 或 `["closing","area"]` 比较两种顺序 |
| `SHOW_PAGES`、`SAVE_RESULTS` | 前者控制逐页表格和图版，后者控制文件保存。只看均值时两者都设为 `False`，仍可看到运行进度 |

每次均按所选页面、处理阶段计算均值。2019 年按实际选到的 Track 分组，并额外给出所选全部页面的 Overall。只选一个 Track 时，两行的数值相同。

`SAVE_RESULTS=True` 时会新建 `results/demo/时间_年份_方法/`，保存逐页和均值 CSV、二值图、误差图及对照图。该目录由 Git 忽略。Notebook 本身可提交，保存到 Notebook 单元格中的输出也会随文件保留。

## 三种传统方法的复现方式

只核对现有统计时使用方式 1，只验证最终方法时使用方式 2，重做全部质量实验时使用方式 3。计时和页面特征统计可单独运行，分别见方式 4 和 5。重跑会改写仓库已跟踪的文件，建议在单独副本中操作。

### 1. 从现有逐页指标更新汇总

以下命令直接调用汇总函数，跳过二值化、绘图和逐像素 DRD 计算。第一条还会读入 2017 图像并更新直方图 NPZ。第二条读取已有的 2019 逐页记录和 2017 均值，依次更新分组表及跨年表。

```powershell
uv run --locked python -B -c "import sys; sys.path.insert(0, 'src'); import master as m; m.load_data(); m.final_2017_summary()"
uv run --locked python -B -c "import sys; sys.path.insert(0, 'src'); import test2019 as t; t.test2019_summary(); t.cross_year_summary()"
```

### 2. 从原图复现选定参数

以下命令生成 2017 年三种方法处理前后的二值图、误差图和评价表，跳过参数搜索。看到 `FINAL_2017_SUMMARY OK` 后再运行 2019 年测试。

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

```powershell
uv run --locked python -B src/test2019.py
```

### 3. 完整复现选参、后处理与跨年测试

```powershell
uv run --locked python -B src/master.py
uv run --locked python -B src/test2019.py
```

1. [master.py](src/master.py) 先做灰度统计和 Otsu，再做 Sauvola 与 Wolf 的单组及网格实验。随后运行独立面积过滤、独立闭运算、两种联合顺序，最后生成 `results/final_2017/` 的四份表。
2. [test2019.py](src/test2019.py) 依次运行 2019 年 60 次评价、分组汇总和跨年比较。最后一步依赖 `results/final_2017/mean_metrics.csv`。2019 年逐页表在所有页面处理完后一次写入，中途中断后重新启动会从头运行。

完整输出在本次实验中约占 **3.74 GiB**。Sauvola 默认重算全部 35 组。Wolf 和后处理会复用已满足检查条件的参数组，日志中的 `LOAD` 表示读取已有结果，`RUN` 表示计算。只保留 CSV、缺少二值图的组会重算。存在性检查无法识别过期参数、损坏的文件或缺失的误差图。若要从零运行，请在独立副本中先将已有的 `results/` 另存到项目外，按上述顺序执行。

### 4. 补充计时

仓库已提供六份所需的 `grid_mean_metrics.csv`，分别位于 Sauvola、Wolf 和四个后处理分支中。保留这些表时可直接运行下列命令。若已移走整个结果目录，请先完成方式 3 中的 `master.py`。两个质量实验脚本均不会生成计时表或结果索引。

```powershell
uv run --locked python -B src/timing.py
```

[timing.py](src/timing.py) 从参数表恢复配置，对每页重新执行二值化和指定的后处理，写入 [四份计时表](results/timing/)。2017 年共 4,420 条逐页记录，2019 年共 60 条。CSV 用秒记录，换算成毫秒需乘 1,000。复测时耗时会随硬件和系统负载变化。

### 5. 补充页面特征统计

下面的命令从原图和 GT 生成[逐页特征和分组均值](results/README.md#page-features)，无需已有实验输出。

```powershell
uv run --locked python -B src/page_features.py
```

[page_features.py](src/page_features.py) 使用选定的 Wolf 窗口 31 计算每页的最小灰度和最大局部标准差。修改 Notebook 的演示参数不会改动这两份表。

### 实现与复现核对

- [局部统计](src/sauvola.py) 采用灰度与平方灰度积分图，每行批量计算所有列，边缘窗口按实际覆盖的像素数求均值和总体标准差。[Wolf](src/wolf.py) 复用相同的统计函数。
- [DRD](src/metrics.py) 分别对 GT 白色、黑色掩码做 5×5 距离加权滤波，在 FP、FN 位置取值。图外权重贡献为零。分母通过完整的 8×8 块内最小值和最大值统计，右侧和底部的不足整块部分舍弃。
- [前景评价](src/metrics.py) 中 Precision、Recall 和 F 各自遇到分母为零时，该项记为 0。调参导致预测全白时，演示会提示图号和处理阶段，并继续统计该页。
- 本次从原图重跑后，两年共 4,480 张二值图和对应误差图均与优化前一致。局部标准差、阈值和 DRD 存在浮点舍入差异，DRD 最大绝对差小于 2×10⁻¹⁰。计时只针对当前实现，未做优化前后速度对比。

<details>
<summary>按阶段单独复现灰度图、参数搜索或后处理对照</summary>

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

各分支的取值范围、逐页表和顺序差值字段见[实验结果索引](results/README.md)。

</details>
