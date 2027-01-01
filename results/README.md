# 实验结果索引

[项目说明与复现命令](../README.md) · [2017 处理前后](final_2017/mean_metrics.csv) · [2019 分组结果](test2019/mean_metrics.csv) · [跨年均值](cross_year/mean_metrics.csv) · [跨年差值](cross_year/delta_metrics.csv)

本目录收录 Otsu、Sauvola 和 Wolf 的实验结果。[计时数据](#timing)包括三种传统方法的逐页记录和分组均值。[页面特征](#page-features)提供两年的图像尺寸、GT 统计、灰度分布与 Wolf 统计量。SauvolaNet 的输出和推理计时见[独立实验说明](../SauvolaNet/README.md)。文中行数不计表头，链接均相对于本目录。

## 1. 写报告用的表格

| 内容 | 文件 | 行数与筛选方式 |
|---|---|---|
| 2017 逐页指标 | [metric_records.csv](final_2017/metric_records.csv) | 120 行，按 `method`、`stage`、`image_id` 查找。raw 表示后处理前，final 表示后处理后 |
| 2017 方法均值 | [mean_metrics.csv](final_2017/mean_metrics.csv) | 6 行，三种方法各有 raw 和 final 两行 |
| 2017 后处理影响 | [逐页差值](final_2017/delta_records.csv) · [汇总变化](final_2017/mean_delta_metrics.csv) | 60 行与 3 行。差值为 final − raw，FP、FN 变化按 20 页求和，五项指标变化取平均 |
| 2019 逐页指标 | [metric_records.csv](test2019/metric_records.csv) | 60 行，按 `track`、`image_id`、`method` 查找，均为完成统一后处理的结果 |
| 2019 方法均值 | [mean_metrics.csv](test2019/mean_metrics.csv) | 9 行，A 和 B 各 10 页，Overall 覆盖全部 20 页。汇总时避免将 Overall 与分组记录重复计入 |
| 两年最终指标 | [mean_metrics.csv](cross_year/mean_metrics.csv) | 6 行，每种方法各有 2017 和 2019 两行 |
| 跨年变化 | [delta_metrics.csv](cross_year/delta_metrics.csv) | 3 行，按算法计算 2019 Overall − 2017 final。同一图号在两年对应不同的图片 |

**数值口径。** 每页先单独计算五个指标，再逐页等权平均。平均 F 直接取逐页 `f_measure` 的均值。CSV 的 `precision`、`recall`、`f_measure` 为小数，显示成百分数时乘 100，差值乘 100 后用百分点表示。PSNR 单位为 dB，越高越好。DRD 越低越好，负的 ΔDRD 表示失真减少。

## 2. 二值图和误差图

每组的 `image/` 存黑字白底二值图，`errormap/` 存误差图。误差图中黑色为正确检出的文字 TP，白色为正确识别的背景 TN，红色为误检 FP，蓝色为漏检 FN。文件末尾的三位数为图号，例如 `017` 对应原图 `17.bmp`。

### 2017 年同页前后对照

| 方法 | 后处理前 | 后处理后 | 灰度图、二值图和 GT 对照 |
|---|---|---|---|
| Otsu | [二值图](otsu/image/) · [误差图](otsu/errormap/) | [二值图](postprocess/area_then_closing/otsu/cross3/area37/image/) · [误差图](postprocess/area_then_closing/otsu/cross3/area37/errormap/) | [处理前图版](otsu/image_comparison/) |
| Sauvola | [二值图](sauvola/w47_k0.2_R128/image/) · [误差图](sauvola/w47_k0.2_R128/errormap/) | [二值图](postprocess/area_then_closing/sauvola/cross3/area37/image/) · [误差图](postprocess/area_then_closing/sauvola/cross3/area37/errormap/) | [处理前图版](sauvola/w47_k0.2_R128/image_comparison/) |
| Wolf | [二值图](wolf/w31_k0.35/image/) · [误差图](wolf/w31_k0.35/errormap/) | [二值图](postprocess/area_then_closing/wolf/cross3/area37/image/) · [误差图](postprocess/area_then_closing/wolf/cross3/area37/errormap/) | [处理前图版](wolf/w31_k0.35/image_comparison/) |

三种方法均先过滤面积小于 37 像素的 8 连通前景块，再用 cross3 闭运算一次。示例可看 Wolf 的 17 号浅字（[处理前](wolf/w31_k0.35/errormap/DIBCO2017_wolf_errormap_017.png) · [处理后](postprocess/area_then_closing/wolf/cross3/area37/errormap/DIBCO2017_wolf_errormap_017.png)）和 20 号行间噪声（[处理前](wolf/w31_k0.35/errormap/DIBCO2017_wolf_errormap_020.png) · [处理后](postprocess/area_then_closing/wolf/cross3/area37/errormap/DIBCO2017_wolf_errormap_020.png)）。

### 2019 年固定参数结果

| 方法 | 最终二值图 | 误差图 |
|---|---|---|
| Otsu | [20 页](test2019/otsu/image/) | [20 页](test2019/otsu/errormap/) |
| Sauvola | [20 页](test2019/sauvola/image/) | [20 页](test2019/sauvola/errormap/) |
| Wolf | [20 页](test2019/wolf/image/) | [20 页](test2019/wolf/errormap/) |

| 原图和标注 | 同页误差图 | 观察位置 |
|---|---|---|
| [A8 原图](../data/2019/trackA/Dataset/8.bmp) · [GT](../data/2019/trackA/GT/8.bmp) | [Otsu](test2019/otsu/errormap/DIBCO2019_trackA_otsu_errormap_008.png) · [Sauvola](test2019/sauvola/errormap/DIBCO2019_trackA_sauvola_errormap_008.png) · [Wolf](test2019/wolf/errormap/DIBCO2019_trackA_wolf_errormap_008.png) | 正文浅字、右侧数字和 GT 排除的装饰边框 |
| [B17 原图](../data/2019/trackB/Dataset/17.bmp) · [GT](../data/2019/trackB/GT/17.bmp) | [Otsu](test2019/otsu/errormap/DIBCO2019_trackB_otsu_errormap_017.png) · [Sauvola](test2019/sauvola/errormap/DIBCO2019_trackB_sauvola_errormap_017.png) · [Wolf](test2019/wolf/errormap/DIBCO2019_trackB_wolf_errormap_017.png) | 纸草中下部的红色误检，比较两种局部方法的差异 |
| [B11 原图](../data/2019/trackB/Dataset/11.bmp) · [GT](../data/2019/trackB/GT/11.bmp) | [Otsu](test2019/otsu/errormap/DIBCO2019_trackB_otsu_errormap_011.png) · [Sauvola](test2019/sauvola/errormap/DIBCO2019_trackB_sauvola_errormap_011.png) · [Wolf](test2019/wolf/errormap/DIBCO2019_trackB_wolf_errormap_011.png) | 上半页浅字的蓝色漏检，以及破洞周围的红色轮廓 |

## 3. 选参和过程材料

**灰度与阈值。** [初始化目录](initialization/) 包含 20 页原图、灰度图与 GT 的对照图，以及 20 页直方图。以 4 号为例，可查[灰度对照](initialization/DIBCO2017_image004.png)、[灰度分布](initialization/DIBCO2017_histogram_004.png)和[类间方差曲线](otsu/threshold_view/DIBCO2017_threshold_004.png)。直方图的前景、背景都以整页像素数归一化。[Otsu 逐页阈值](otsu/records.csv) 中的 variance 为所选阈值对应的类间方差。

| 局部方法 | 参数组均值 | 逐页数据 | 初始单组的均值、标准差和阈值图 | 正式选定参数 |
|---|---|---|---|---|
| Sauvola | [35 行](sauvola/grid_mean_metrics.csv) | [700 行](sauvola/grid_metrics.csv) | [w=31，k=0.20，R=128](sauvola/w31_k0.2_R128/local_statistics_view/) | [w=47，k=0.20，R=128](sauvola/w47_k0.2_R128/records.csv) |
| Wolf | [56 行](wolf/grid_mean_metrics.csv) | [1,120 行](wolf/grid_metrics.csv) | [w=47，k=0.20](wolf/w47_k0.2/local_statistics_view/) | [w=31，k=0.35](wolf/w31_k0.35/records.csv) |

两种方法各自按 2017 年 20 页平均 F 选参。引用局部统计图时使用图所在目录的初始参数。网格总表已包含初始单组结果。

### 后处理对照

| 实验 | 逐页记录 | 按方法及参数平均 | 跨方法平均 |
|---|---|---|---|
| 面积过滤 | [480 行](postprocess/remove_small_components/grid_metrics.csv) | [24 行](postprocess/remove_small_components/grid_mean_metrics.csv) | [8 档](postprocess/remove_small_components/area_mean_metrics.csv) |
| 独立闭运算 | [300 行](postprocess/repair_broken_strokes/grid_metrics.csv) | [15 行](postprocess/repair_broken_strokes/grid_mean_metrics.csv) | [5 档](postprocess/repair_broken_strokes/closing_mean_metrics.csv) |
| 先闭运算再过滤 | [960 行](postprocess/closing_then_area/grid_metrics.csv) | [48 行](postprocess/closing_then_area/grid_mean_metrics.csv) | [16 组](postprocess/closing_then_area/joint_mean_metrics.csv) |
| 先过滤再闭运算 | [960 行](postprocess/area_then_closing/grid_metrics.csv) | [48 行](postprocess/area_then_closing/grid_mean_metrics.csv) | [16 组](postprocess/area_then_closing/joint_mean_metrics.csv) |

- 面积档位为 1、2、5、10、17、26、37、50，其中 1 复用原始结果。独立闭运算有原始对照及 cross3、rect3、cross5、rect5 四种核。
- 两种联合顺序各使用四种核和面积 5、10、17、37。比较顺序时读取先过滤分支的 `delta_f_measure_closing_then_area`，正值表示同参数下先过滤的 F 更高。
- 每个参数目录的 `metric_records.csv` 是逐页记录，`mean_metrics.csv` 是该组的平均指标。网格表已经汇总这些记录，统计时只选一个层级。

<a id="timing"></a>

## 4. 计时记录与筛选方法

| 数据集 | 逐页计时 | 参数组均值 | 核对依据 |
|---|---|---|---|
| 2017 | [4,420 行](timing/timing_2017_records.csv) | [221 行](timing/timing_2017_summary.csv) | 每组 20 页，track 为 Overall |
| 2019 | [60 行](timing/timing_2019_records.csv) | [9 行](timing/timing_2019_summary.csv) | A、B 各 10 页，Overall 由 20 页直接计算，每种方法各 3 行 |

**字段与单位。** 每张图每组配置执行一次。逐页表中的 `binarize_time`、`area_time`、`closing_time` 分别为二值化、面积过滤、闭运算的秒数，未执行的步骤记 0。`total_time` 是三者之和。汇总列加前缀 `mean_`，`image_count` 给出页数。显示为毫秒时乘 1,000，先求均值再舍入。

| 2017 年 stage | 配置数 | 筛选与对照 |
|---|---:|---|
| `raw` | 92 | Otsu 1 组、Sauvola 35 组、Wolf 56 组。选定参数见上文 |
| `remove_small_components` | 21 | 每种方法 7 档，面积 1 的原始对照计入 raw |
| `repair_broken_strokes` | 12 | 每种方法 4 种核，原始对照计入 raw |
| `closing_then_area` | 48 | 每种方法 4 种核 × 4 档面积，先闭后过滤 |
| `area_then_closing` | 48 | 同样的组合，先过滤后闭运算 |

**对齐质量和耗时。** 2017 质量表的 `stage=final` 对应计时表的 `stage=area_then_closing`、`min_area=37`、`closing_config_name=cross3`。筛选后再按方法匹配，逐页比较需再按图号匹配。2019 年只测最终方案，按方法和 Track 匹配。空参数表示该方法用不到这一项，分组时需保留空值。

| 最终配置 | 2017 二值化 | 2017 面积过滤 | 2017 闭运算 | 2017 总计 | 2019 Overall 总计 |
|---|---:|---:|---:|---:|---:|
| Otsu | 11.27 | 19.99 | 14.21 | 45.47 | 56.97 |
| Sauvola | 111.50 | 20.35 | 14.16 | 146.01 | 198.42 |
| Wolf | 112.54 | 19.92 | 14.18 | 146.64 | 199.19 |

上表单位为毫秒/页。每组从灰度图开始独立计时，含算法内部检查及少量参数准备。读图、灰度化、评价（含 DRD）、绘图和保存均排除。计算后处理占比时应取同一行的各阶段时间，避免用两次独立测量的差值估计。复测命令见[项目说明](../README.md)。

<a id="page-features"></a>

## 5. 数据集几何与算法统计特征

[逐页特征表](page_features/page_features.csv) 共 40 行，每页一行。[分组均值表](page_features/group_mean_features.csv) 共 4 行，分别为 2017 Overall、2019 A、2019 B、2019 Overall。两份表由 [page_features.py](../src/page_features.py) 从原图和 GT 生成。

| 字段 | 定义及单位 |
|---|---|
| `width`、`height`、`pixels` | 宽、高和整页像素数，`pixels = width × height` |
| `gt_fg_pixels`、`gt_fg_ratio` | GT 黑色文字像素数及其占整页像素的比例 |
| `gt_cc_count`、`gt_cc_median_area` | GT 前景的 8 连通域数量和各连通域面积的中位数，面积单位为像素 |
| `gt_lt37_pixels`、`gt_lt37_pixel_ratio` | 面积严格小于 37 的 GT 前景块所含的文字像素数及其占 **GT 全部文字像素** 的比例 |
| `gt_median_stroke_width` | 由 GT 内部距离变换的局部极大值估计的笔宽中位数，单位为原图像素 |
| `fg_gray_mean`、`bg_gray_mean` | 用 GT 划分原图灰度，分别求文字与背景的平均灰度 |
| `hist_overlap` | 前景、背景各自归一化为总和为 1 的灰度直方图，逐灰度级取两者较小值后求和，范围 0～1。与第 3 节用整页像素数归一化的图版口径不同 |
| `wolf_w_size`、`M`、`s_max` | Wolf 窗口边长 31、该页最小灰度、该页所有窗口中最大的局部总体标准差 |

汇总表中的 `mean_` 列对逐页特征等权平均。中位面积和笔宽先逐页取中位数，再对各页求均值。与质量表合并时，先按年份选择相应数据，2017 年按 `image_id` 匹配，2019 年按 `track` 和 `image_id` 匹配。每页特征会对应多个算法或阶段，统计页面分布时直接使用逐页特征表。

## 6. 本地演示与仓库收录范围

[演示入口](../demo.ipynb) 的[使用说明](../README.md#demo)列出了选页、算法和后处理参数。开启保存后，每次在 `results/demo/时间_年份_方法/` 生成以下文件。

| 文件 | 内容 |
|---|---|
| `metric_records.csv` | 每页每阶段一行，含当时的参数、TP、FP、FN、TN 和五项评价指标 |
| `mean_metrics.csv` | 按阶段和分组给出所选页数及五项均值。2019 年 Overall 只覆盖本次选页，即便只选一个 Track 也会生成 |
| `图号_阶段_binary.png`、`图号_阶段_errormap.png`、`comparison_图号.png` | 各阶段二值图、误差图和每页一张的对照图 |

`results/demo/` 整个目录由 Git 忽略。演示可任意选页和改参数，报告中的正式结果以第 1 节为准。

正式结果的收录范围为 564 份 CSV（含四份计时表和两份页面特征表）、520 张 PNG 和 2 份 NPZ（[直方图](initialization/DIBCO2017_histograms.npz)、[Otsu 阈值及类间方差](otsu/otsu_thresholds_variances.npz)），合计约 199 MiB。完整重跑的本地目录还包含其余参数的图版及 40 份局部统计矩阵。需要其他图版时可按[项目说明](../README.md)复现相应阶段。
