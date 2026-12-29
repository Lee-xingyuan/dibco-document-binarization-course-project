# CSU DIP Group14
# Course project on document image binarization using the DIBCO benchmark.
#
#
#
#


import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd
from datetime import datetime

import datasetInit as dsi
import analysis as aly
import metrics as ms
import drawer as dw

import otsu
import sauvola
import wolf
import postprocess as pp

ROOT=Path(__file__).resolve().parent.parent #获取项目根目录
# print(ROOT)

TRAIN_DATA_DIR=ROOT/"data"/"2017"



image_ids=[]
fg_hists=[] # 直方图
bg_hists=[]
ori_rgb_lists=[]
ori_gray_lists=[]
gt_lists=[]
overall_hists=[]

fg_hists_matrix=None
bg_hists_matrix=None
overall_hists_matrix=None
overall_hists_matrix_norm=None

def load_data():
    """
    读取数据，获得基础的直方图信息
    注意这个函数目前只推荐运行一次!
    """
    # 初始化
    image_ids.clear()
    fg_hists.clear()
    bg_hists.clear()
    ori_rgb_lists.clear()
    ori_gray_lists.clear()
    gt_lists.clear()
    overall_hists.clear()
    global fg_hists_matrix #python局部定义默认是创建局部变量，导致全局变量未能如愿更新!!!!
    global bg_hists_matrix
    global overall_hists_matrix
    global overall_hists_matrix_norm
    fg_hists_matrix=None
    bg_hists_matrix=None
    overall_hists_matrix=None
    overall_hists_matrix_norm=None

    OUTPUT_DIR=ROOT/"results"/"initialization"
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)

    image_pairs_path=dsi.get_image_pairs_path(TRAIN_DATA_DIR)

    for pair_p in image_pairs_path:
        image_id=pair_p["image_id"]
        ori_rgb,ori_gray,gt=dsi.load_image_pair(pair_p["ori_path"],pair_p["gt_path"])
        ori_rgb_lists.append(ori_rgb)
        ori_gray_lists.append(ori_gray)
        gt_lists.append(gt)

        fg_hist,bg_hist=aly.analyze_image_pairs(ori_gray,gt)
        image_ids.append(image_id)
        fg_hists.append(fg_hist)
        bg_hists.append(bg_hist)
        overall_hists.append(aly.get_single_hist(ori_gray))



    fg_hists_matrix=np.stack(fg_hists,axis=0)
    bg_hists_matrix=np.stack(bg_hists,axis=0)
    overall_hists_matrix=np.stack(overall_hists,axis=0)
    overall_hists_matrix_norm=aly.normalize_hist_matrix(overall_hists_matrix)

    np.savez_compressed( #把像素直方图拼接成矩阵然后存储
        OUTPUT_DIR/"DIBCO2017_histograms.npz",
        image_ids=image_ids,
        fg_hists_matrix=fg_hists_matrix,
        bg_hists_matrix=bg_hists_matrix,
    )
    print("load_data finished: ",datetime.now().strftime("%H:%M:%S"))

def initial_hist_view():
    """
    根据基本直方图信息，绘制直方图图表
    """
    OUTPUT_DIR=ROOT/"results"/"initialization"
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    for i in range(len(image_ids)):
        image_id=image_ids[i]
        ori_rgb=ori_rgb_lists[i]
        ori_gray=ori_gray_lists[i]
        gt=gt_lists[i]
        data=[ori_rgb,ori_gray,gt]
        titles=["Original","Grayscale","Ground Truth"]
        filename=f"DIBCO2017_image{image_id:03d}.png"
        save_path=OUTPUT_DIR/filename
        dw.draw_three_image(images=data,titles=titles,save_path=save_path,axissetting="off")

    over_norm_matrix,fg_norm_matrix,bg_norm_matrix=aly.normalize_hist_pairs(fg_hists_matrix,bg_hists_matrix)

    for i in range(len(image_ids)):
        image_id=image_ids[i]
        data=[over_norm_matrix[i],fg_norm_matrix[i],bg_norm_matrix[i]]
        titles=["Overall","Foreground","Background"]
        filename=f"DIBCO2017_histogram_{image_id:03d}.png"
        save_path=OUTPUT_DIR/filename
        dw.draw_three_hist(
            datas=data,
            titles=titles,
            save_path=save_path,
            xlabel="Gray Level",
            ylabel="Probability",
            sharex=True,
            sharey=False,
        )
    print("initial_hist_view finished: ",datetime.now().strftime("%H:%M:%S"))
        

def otsu_exper():
    """
    执行otsu算法，获取最优阈值，各阈值对应的类间方差信息，存储数据
    返回阈值列表和类间方差矩阵
    """
    OUTPUT_DIR=ROOT/"results"/"otsu"
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    save_path_image=OUTPUT_DIR/"image"
    save_path_image.mkdir(parents=True,exist_ok=True)
    records=[]
    thresholds=[]
    variances=[]
    for i in range(len(image_ids)):
        image_id=image_ids[i]
        lim,ro_list=otsu.otsu_information(overall_hists_matrix_norm[i])
        binary_result=otsu.make_binary(ori_gray_lists[i],lim)
        record={
            "image_id":image_id,
            "threshold":lim,
            "variance":ro_list[lim],
        }
        records.append(record)
        thresholds.append(lim)
        variances.append(ro_list)
        filename=f"DIBCO2017_otsu_binary_{image_id:03d}.png"
        cv2.imwrite(str(save_path_image/filename),binary_result)

    dw.save_csv(
        data=records,
        save_path=OUTPUT_DIR/"records.csv",
    )

    thresholds_array=np.asarray(thresholds)
    variances_matrix=np.stack(variances,axis=0)
    np.savez_compressed(
        OUTPUT_DIR/"otsu_thresholds_variances.npz",
        image_ids=image_ids,
        thresholds=thresholds_array,
        variances=variances_matrix,
    )
    print("otsu_exper finished: ",datetime.now().strftime("%H:%M:%S"))
    return (thresholds_array,variances_matrix)

def otsu_view(thresholds_array,variances_matrix):
    OUTPUT_DIR=ROOT/"results"/"otsu"
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    THRESHOLD_DIR=OUTPUT_DIR/"threshold_view"
    IMAGE_COMPARISON_DIR=OUTPUT_DIR/"image_comparison"
    THRESHOLD_DIR.mkdir(parents=True,exist_ok=True)
    IMAGE_COMPARISON_DIR.mkdir(parents=True,exist_ok=True)
    # 绘制阈值选择图像
    for i in range(len(image_ids)):
        image_id=image_ids[i]
        hist=overall_hists_matrix_norm[i]
        threshold=thresholds_array[i]
        variances=variances_matrix[i]
        dw.special_draw_hist_and_variances_for_threshold(
            image_id=image_id,
            hist=hist,
            threshold=threshold,
            variances=variances,
            save_path_parent=THRESHOLD_DIR,
        )

    # 绘制二值化结果图
    for i in range(len(image_ids)):
        image_id=image_ids[i]
        threshold=thresholds_array[i]
        otsu_filename=f"DIBCO2017_otsu_binary_{image_id:03d}.png"
        otsu_image=cv2.imread(
            str(OUTPUT_DIR/"image"/otsu_filename),
            cv2.IMREAD_GRAYSCALE,
        )
        ori=ori_gray_lists[i]
        gt=gt_lists[i]
        data=[ori,otsu_image,gt]
        titles=[
            "Grayscale",
            f"Otsu(T={threshold})",
            "Ground Truth",
        ]
        filename=f"DIBCO2017_otsu_comparison_{image_id:03d}.png"
        save_path=IMAGE_COMPARISON_DIR/filename
        dw.draw_three_image(
            images=data,
            titles=titles,
            save_path=save_path,
            interpolationsetting="nearest",
        )

    print("otsu_view finished: ",datetime.now().strftime("%H:%M:%S"))

def eval_exper(
        output_dir:Path, #某组实验的结果目录
        method:str,
        dataset_name="DIBCO2017", #数据集名称，用于构造文件名
        save_errormap=True, #是否保存误差图
):
    assert output_dir.is_dir()
    OUTPUT_DIR=output_dir
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    IMAGE_DIR=OUTPUT_DIR/"image"
    IMAGE_DIR.mkdir(parents=True,exist_ok=True)
    ERROR_MAP_DIR=OUTPUT_DIR/"errormap"
    if save_errormap:
        ERROR_MAP_DIR.mkdir(parents=True,exist_ok=True)

    metric_records=[]

    for i in range(len(image_ids)):
        image_id=image_ids[i]
        binary_filename=(
            f"{dataset_name}_{method}_binary_{image_id:03d}.png"
        )
        pred=cv2.imread(
            str(IMAGE_DIR/binary_filename),
            cv2.IMREAD_GRAYSCALE,
        )
        gt=gt_lists[i]

        #评测各种指标；如果要加指标请修改metric对应函数
        metric_dict=ms.eval_pair(pred,gt)
        metric_record={ #加上id信息
            "image_id":image_id,
            **metric_dict,
        }
        metric_records.append(metric_record)

        if save_errormap: #if需要errormap...
            assert ERROR_MAP_DIR.is_dir() #存在且是目录
            error_image_rgb=ms.get_error_imagematrix(pred,gt)
            error_image_bgr=cv2.cvtColor(error_image_rgb,cv2.COLOR_RGB2BGR)
            error_image_bgr_filename=(
                f"{dataset_name}_{method}_errormap_{image_id:03d}.png"
            )
            cv2.imwrite(str(ERROR_MAP_DIR/error_image_bgr_filename),error_image_bgr)

    df=dw.save_csv(
        data=metric_records,
        save_path=OUTPUT_DIR/"metric_records.csv",
    )
    columns=["precision","recall","f_measure","psnr","drd"] #要计算平均指标的键，有新指标记得往这里加
    mean_metrics_df=df[columns].mean().to_frame().T
    mean_metrics_df.to_csv( #平均指标数据
        OUTPUT_DIR/"mean_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )
    print(f"eval_exper(method={str(method)} , dir={str(output_dir)}) finished: ",datetime.now().strftime("%H:%M:%S"))
    return (df,mean_metrics_df)

def sauvola_exper(w_size,k,R=128,save_local_statistics=True):
    """
    做实验，并保存数据和绘图
    """
    assert w_size%2==1 #w_size必须为奇数!!!!

    packname=f"w{w_size}_k{k:g}_R{R:g}"
    OUTPUT_DIR=ROOT/"results"/"sauvola"/packname
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    IMAGE_DIR = OUTPUT_DIR / "image"
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    if save_local_statistics:
        LOCAL_STATISTICS_DATA_DIR=OUTPUT_DIR/"local_statistics_data"
        LOCAL_STATISTICS_DATA_DIR.mkdir(parents=True,exist_ok=True)


    records=[]

    for i in range(len(image_ids)):
        image_id=image_ids[i]
        gray=ori_gray_lists[i]
        gt=gt_lists[i]
        mean_matrix,std_matrix,threshold_matrix=sauvola.sauvola(gray,w_size,k,R)

        binary_result=sauvola.make_binary(gray,threshold_matrix)
        # 保存二值化结果图
        binary_filename=f"DIBCO2017_sauvola_binary_{image_id:03d}.png" 
        cv2.imwrite(str(IMAGE_DIR/binary_filename),binary_result)
        #保存必要的参数和指标等，最后会存为csv表；以后有新的参数可以加入这个接口
        records.append(
            {
                "image_id":image_id,
                "w_size":w_size,
                "k":k,
                "R":R,
            }
        )

        #保存sauvola方法直接产出的数据
        if save_local_statistics:
            assert LOCAL_STATISTICS_DATA_DIR.is_dir()
            statistics_filename=f"DIBCO2017_statistics_{image_id:03d}.npz"
            np.savez_compressed(
                LOCAL_STATISTICS_DATA_DIR/statistics_filename,
                image_id=image_id,
                mean=mean_matrix,
                std=std_matrix,
                threshold=threshold_matrix,
            )

    #保存基本参数和指标信息为csv
    df=dw.save_csv(
        data=records,
        save_path=OUTPUT_DIR/"records.csv",
    )

    print(f"sauvola_exper(w_size={w_size},k={k},R={R}) finished: ",datetime.now().strftime("%H:%M:%S"))
    return OUTPUT_DIR

def sauvola_view(output_dir:Path,draw_local_statistics=True):
    """
    读取某组sauvola实验结果
    绘制图像
    """
    OUTPUT_DIR=output_dir
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    IMAGE_DIR = OUTPUT_DIR / "image"
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    IMAGE_COMPARISON_DIR=OUTPUT_DIR/"image_comparison"
    IMAGE_COMPARISON_DIR.mkdir(parents=True,exist_ok=True)

    LOCAL_STATISTICS_DATA_DIR=OUTPUT_DIR/"local_statistics_data" #注意这里data_dir不由view函数负责
    if draw_local_statistics:
        LOCAL_STATISTICS_VIEW_DIR=OUTPUT_DIR/"local_statistics_view"
        LOCAL_STATISTICS_VIEW_DIR.mkdir(parents=True,exist_ok=True)

    #读取records.csv，并设置以image_id为索引方便访问
    df=pd.read_csv(OUTPUT_DIR/"records.csv")
    df=df.set_index("image_id")

    for i in range(len(image_ids)):
        image_id=image_ids[i]
        gray=ori_gray_lists[i]
        gt=gt_lists[i]

        # 以后有新的参数都可以在这里插入新代码
        w_size=df.loc[image_id,"w_size"]
        k=df.loc[image_id,"k"]
        R=df.loc[image_id,"R"]

        # 读取sauvola方法产出的各种局部统计量
        if draw_local_statistics:
            assert LOCAL_STATISTICS_DATA_DIR.is_dir()
            statistics_npz_filename=f"DIBCO2017_statistics_{image_id:03d}.npz"
            statistics_npz_path=LOCAL_STATISTICS_DATA_DIR/statistics_npz_filename
            with np.load(statistics_npz_path) as st_data:
                mean_matrix=st_data["mean"]
                std_matrix=st_data["std"]
                threshold_matrix=st_data["threshold"]

        #读取sauvola产出的二值图
        binary_filename=f"DIBCO2017_sauvola_binary_{image_id:03d}.png" 
        binary_path=IMAGE_DIR/binary_filename
        binary_image=cv2.imread(
            str(binary_path),
            cv2.IMREAD_GRAYSCALE,
        )

        #sauvola局部统计量可视化图(mean,std,threshold)
        if draw_local_statistics:
            assert LOCAL_STATISTICS_VIEW_DIR.is_dir()
            local_statistics_filename=f"DIBCO2017_statistics_{image_id:03d}.png"
            dw.special_draw_local_statistics(
                mean_matrix=mean_matrix,
                std_matrix=std_matrix,
                threshold_matrix=threshold_matrix,
                image_id=image_id,
                method_title=f"Sauvola(w={w_size},k={k:g},R={R:g})",
                save_path=LOCAL_STATISTICS_VIEW_DIR/local_statistics_filename
            )

        #绘制ori_gray,sauvola_pred,gt三联图
        comparison_filename=f"DIBCO2017_sauvola_comparison_{image_id:03d}.png"
        dw.draw_three_image(
            images=[gray,binary_image,gt],
            titles=[
                "Grayscale",
                f"Sauvola(w={w_size},k={k:g},R={R:g})",
                "Ground Truth",
            ],
            save_path=IMAGE_COMPARISON_DIR/comparison_filename,
            interpolationsetting="nearest",
        )

    print(f"sauvola_view finished: ",datetime.now().strftime("%H:%M:%S"))

def sauvola_grid_exper(run_w_sizes=None):
    """
    sauvola多组参数实验
    不会输出局部统计数据在本机目录
    可以指定参数子集，但是要求不在当次实验范围但在总范围list里的参数组必须有数据
    """
    print(f"<--- Now [sauvola_grid_exper] started --->: ",datetime.now().strftime("%H:%M:%S"))

    OUTPUT_DIR=ROOT/"results"/"sauvola"
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)

    w_sizes=[15,23,31,39,47,55,63]
    k_values=[0.10,0.15,0.20,0.25,0.30]
    R=128

    if run_w_sizes is None:
        run_w_sizes=w_sizes

    assert set(run_w_sizes).issubset(set(w_sizes))

    debug_count__=0
    debug_expected_sonexpernumbers=len(w_sizes)*len(k_values)
    assert debug_expected_sonexpernumbers>0

    all_metrics_dfs=[]
    all_mean_metrics_dfs=[]

    for w_size_now in w_sizes:
        for k_now in k_values:
            #如果参数是指定的参数，那么就做，否则直接读取
            if w_size_now in run_w_sizes:
                debug_action__="RUN"
                # Sauvola
                sauvola_out_dir=sauvola_exper(
                    w_size=w_size_now,
                    k=k_now,
                    R=R,
                    save_local_statistics=False,
                )
                sauvola_view(
                    output_dir=sauvola_out_dir,
                    draw_local_statistics=False,
                )
                metrics_df,mean_metrics_df=eval_exper(
                    output_dir=sauvola_out_dir,
                    method="sauvola",
                )
            else:
                debug_action__="LOAD"
                packname=f"w{w_size_now}_k{k_now:g}_R{R:g}"
                sauvola_out_dir=OUTPUT_DIR/packname
                assert sauvola_out_dir.is_dir()
                assert (sauvola_out_dir/"metric_records.csv").is_file()
                assert (sauvola_out_dir/"mean_metrics.csv").is_file()
                metrics_df=pd.read_csv(
                    sauvola_out_dir/"metric_records.csv"
                )
                mean_metrics_df=pd.read_csv(
                    sauvola_out_dir/"mean_metrics.csv"
                )
            #把收集的指标信息额外汇总一下
            metrics_df_padded=metrics_df.assign( #添加上参数信息，生成新的dataframe
                w_size=w_size_now,
                k=k_now,
                R=R,
            )
            mean_metrics_df_padded=mean_metrics_df.assign(
                w_size=w_size_now,
                k=k_now,
                R=R,
            )
            all_metrics_dfs.append(metrics_df_padded)
            all_mean_metrics_dfs.append(mean_metrics_df_padded)

            debug_count__+=1
            print(f"[{debug_action__}](w_size={w_size_now},k={k_now},R={R}) ok, {debug_count__}/{debug_expected_sonexpernumbers}:",datetime.now().strftime("%H:%M:%S"))

    #实验完毕
    #把收集到的dataframe拼接在一起
    grid_metric_df=pd.concat(
        all_metrics_dfs,
        axis=0,
        ignore_index=True,
    )
    grid_mean_metric_df=pd.concat(
        all_mean_metrics_dfs,
        axis=0,
        ignore_index=True,
    )

    #为了保证新做实验和旧实验的兼容，这里必须要检查一下数据完整性和不重复性
    assert len(grid_metric_df)==(
        len(w_sizes)*len(k_values)*len(image_ids)
    )
    assert len(grid_mean_metric_df)==(
        len(w_sizes)*len(k_values)
    )
    assert not grid_metric_df.duplicated(
        subset=["w_size","k","R","image_id"]
    ).any()

    assert not grid_mean_metric_df.duplicated(
        subset=["w_size","k","R"]
    ).any()

    #无论新实验旧实验，这里的指标汇总都会重新输出，避免可能的繁琐的维护
    grid_metric_df.to_csv(
        OUTPUT_DIR/"grid_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )
    grid_mean_metric_df.to_csv(
        OUTPUT_DIR/"grid_mean_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print(f"<<<- Now [sauvola_grid_exper] finished, {debug_count__}/{debug_expected_sonexpernumbers} in total ->>>: ",datetime.now().strftime("%H:%M:%S"))

def wolf_exper(w_size,k,save_local_statistics=True):
    """
    执行wolf单组实验，保存二值化结果、指标，以及可选的局部统计量
    """
    assert w_size%2==1 #w_size必须为奇数!!!!

    packname=f"w{w_size}_k{k:g}"
    OUTPUT_DIR=ROOT/"results"/"wolf"/packname
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    IMAGE_DIR = OUTPUT_DIR / "image"
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    if save_local_statistics:
        LOCAL_STATISTICS_DATA_DIR=OUTPUT_DIR/"local_statistics_data"
        LOCAL_STATISTICS_DATA_DIR.mkdir(parents=True,exist_ok=True)


    records=[]

    for i in range(len(image_ids)):
        image_id=image_ids[i]
        gray=ori_gray_lists[i]
        gt=gt_lists[i]
        mean_matrix,std_matrix,threshold_matrix,M,s_max=wolf.wolf(gray,w_size,k)

        binary_result=wolf.make_binary(gray,threshold_matrix)
        # 保存二值化结果图
        binary_filename=f"DIBCO2017_wolf_binary_{image_id:03d}.png" 
        cv2.imwrite(str(IMAGE_DIR/binary_filename),binary_result)
        #保存必要的参数和指标等，最后会存为csv表；以后有新的参数可以加入这个接口
        records.append(
            {
                "image_id":image_id,
                "w_size":w_size,
                "k":k,
                "M":M,
                "s_max":s_max,
            }
        )

        #保存方法直接产出的数据
        if save_local_statistics:
            assert LOCAL_STATISTICS_DATA_DIR.is_dir()
            statistics_filename=f"DIBCO2017_statistics_{image_id:03d}.npz"
            np.savez_compressed(
                LOCAL_STATISTICS_DATA_DIR/statistics_filename,
                image_id=image_id,
                mean=mean_matrix,
                std=std_matrix,
                threshold=threshold_matrix,
            )

    #保存基本参数和指标信息为csv
    df=dw.save_csv(
        data=records,
        save_path=OUTPUT_DIR/"records.csv",
    )

    print(f"wolf_exper(w_size={w_size},k={k}) finished: ",datetime.now().strftime("%H:%M:%S"))
    return OUTPUT_DIR


def wolf_view(output_dir:Path,draw_local_statistics=True):
    """
    读取某组wolf实验结果
    绘制局部统计量和二值化对比图
    """
    OUTPUT_DIR=output_dir
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    IMAGE_DIR = OUTPUT_DIR / "image"
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    IMAGE_COMPARISON_DIR=OUTPUT_DIR/"image_comparison"
    IMAGE_COMPARISON_DIR.mkdir(parents=True,exist_ok=True)

    LOCAL_STATISTICS_DATA_DIR=OUTPUT_DIR/"local_statistics_data" #注意这里data_dir不由view函数负责
    if draw_local_statistics:
        LOCAL_STATISTICS_VIEW_DIR=OUTPUT_DIR/"local_statistics_view"
        LOCAL_STATISTICS_VIEW_DIR.mkdir(parents=True,exist_ok=True)

    #读取records.csv，并设置以image_id为索引方便访问
    df=pd.read_csv(OUTPUT_DIR/"records.csv")
    df=df.set_index("image_id")

    for i in range(len(image_ids)):
        image_id=image_ids[i]
        gray=ori_gray_lists[i]
        gt=gt_lists[i]

        # 以后有新的参数都可以在这里插入新代码
        w_size=df.loc[image_id,"w_size"]
        k=df.loc[image_id,"k"]
        M=df.loc[image_id,"M"]
        s_max=df.loc[image_id,"s_max"]

        # 读取wolf方法产出的各种局部统计量
        if draw_local_statistics:
            assert LOCAL_STATISTICS_DATA_DIR.is_dir()
            statistics_npz_filename=f"DIBCO2017_statistics_{image_id:03d}.npz"
            statistics_npz_path=LOCAL_STATISTICS_DATA_DIR/statistics_npz_filename
            with np.load(statistics_npz_path) as st_data:
                mean_matrix=st_data["mean"]
                std_matrix=st_data["std"]
                threshold_matrix=st_data["threshold"]

        #读取wolf产出的二值图
        binary_filename=f"DIBCO2017_wolf_binary_{image_id:03d}.png" 
        binary_path=IMAGE_DIR/binary_filename
        binary_image=cv2.imread(
            str(binary_path),
            cv2.IMREAD_GRAYSCALE,
        )

        #wolf局部统计量可视化图(mean,std,threshold)
        if draw_local_statistics:
            assert LOCAL_STATISTICS_VIEW_DIR.is_dir()
            local_statistics_filename=f"DIBCO2017_statistics_{image_id:03d}.png"
            method_title=(
                f"Wolf(w={w_size},k={k:g},M={M:g},s_max={s_max:.2f})"
            )
            dw.special_draw_local_statistics(
                mean_matrix=mean_matrix,
                std_matrix=std_matrix,
                threshold_matrix=threshold_matrix,
                image_id=image_id,
                method_title=method_title,
                save_path=LOCAL_STATISTICS_VIEW_DIR/local_statistics_filename
            )

        #绘制ori_gray,pred,gt三联图
        comparison_filename=f"DIBCO2017_wolf_comparison_{image_id:03d}.png"
        dw.draw_three_image(
            images=[gray,binary_image,gt],
            titles=[
                "Grayscale",
                f"Wolf(w={w_size},k={k:g})",
                "Ground Truth",
            ],
            save_path=IMAGE_COMPARISON_DIR/comparison_filename,
            interpolationsetting="nearest",
        )

    print(f"wolf_view finished: ",datetime.now().strftime("%H:%M:%S"))

def wolf_grid_exper():
    """
    Wolf多组实验
    对于已完成的实验直接读取，只做未完成的实验
    最后统一汇总指标和平均指标
    """
    print(f"<--- Now [wolf_grid_exper] started --->: ",datetime.now().strftime("%H:%M:%S"))

    OUTPUT_DIR=ROOT/"results"/"wolf"
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)

    w_sizes=[15,23,31,39,47,55,63]
    k_values=[
        0.15,0.20,0.25,0.30,
        0.35,0.40,0.45,0.50,
    ]

    all_metrics_dfs=[]
    all_mean_metrics_dfs=[]

    debug_count__=0
    debug_expected_sonexpernumbers=(
        len(w_sizes)*len(k_values)
    )
    debug_run_count=0
    debug_load_count=0

    for w_size_now in w_sizes:
        for k_now in k_values:
            packname=f"w{w_size_now}_k{k_now:g}"
            wolf_out_dir=OUTPUT_DIR/packname

            #做了一定的跳过已做的设计，不过只能用来加速重复的函数调用，所以不要随意中断！
            records_path=wolf_out_dir/"records.csv"
            metrics_path=wolf_out_dir/"metric_records.csv"
            mean_metrics_path=wolf_out_dir/"mean_metrics.csv"
            files_need_check=[
                records_path,
                metrics_path,
                mean_metrics_path,
            ]
            finished_check=all(
                path.is_file() for path in files_need_check
            )
            image_need_finished_check=all(
                (
                    wolf_out_dir/"image"
                    /f"DIBCO2017_wolf_binary_{image_id:03d}.png"
                ).is_file()
                for image_id in image_ids
            )
            if finished_check and image_need_finished_check:
                debug_action__="LOAD"
                debug_load_count+=1
            else:
                debug_action__="RUN"
                debug_run_count+=1
                wolf_out_dir=wolf_exper(
                    w_size=w_size_now,
                    k=k_now,
                    save_local_statistics=False,
                )
                wolf_view(
                    output_dir=wolf_out_dir,
                    draw_local_statistics=False,
                )
                eval_exper(
                    output_dir=wolf_out_dir,
                    method="wolf",
                )

            records_df=pd.read_csv(
                wolf_out_dir/"records.csv"
            )
            metrics_df=pd.read_csv(
                wolf_out_dir/"metric_records.csv"
            )
            mean_metrics_df=pd.read_csv(
                wolf_out_dir/"mean_metrics.csv"
            )
            #因为wolf有自适应的M和s_max参数，所以需要把这些参数分别统计起来，也即将record和metric按照image_id合并
            assert len(records_df)==len(image_ids)
            assert len(metrics_df)==len(image_ids)
            assert set(records_df["image_id"])==set(image_ids)
            assert set(metrics_df["image_id"])==set(image_ids)
            metrics_df_padded=metrics_df.merge(
                records_df,
                on="image_id",
                how="inner", #按image_id内连接，类似sql
                validate="one_to_one",
            )
            mean_metrics_df_padded=mean_metrics_df.assign( #平均指标统计M和s_max没意义，所以不用合并这两个参数
                w_size=w_size_now,
                k=k_now,
            )
            all_metrics_dfs.append(metrics_df_padded)
            all_mean_metrics_dfs.append(mean_metrics_df_padded)

            debug_count__+=1
            print(f"[{debug_action__}](w_size={w_size_now},k={k_now}) ok, {debug_count__}/{debug_expected_sonexpernumbers}:",datetime.now().strftime("%H:%M:%S"))

    #合并所有组
    grid_metric_df=pd.concat(
        all_metrics_dfs,
        axis=0,
        ignore_index=True,
    )
    grid_mean_metric_df=pd.concat(
        all_mean_metrics_dfs,
        axis=0,
        ignore_index=True,
    )
    #针对中断、补做等可能导致的缺失和重复做检查
    assert len(grid_metric_df)==(
        len(w_sizes)*len(k_values)*len(image_ids)
    )
    assert len(grid_mean_metric_df)==(
        len(w_sizes)*len(k_values)
    )
    assert not grid_metric_df.duplicated(
        subset=["w_size","k","image_id"]
    ).any()
    assert not grid_mean_metric_df.duplicated(
        subset=["w_size","k"]
    ).any()
    assert not grid_metric_df.isna().any().any()
    assert not grid_mean_metric_df.isna().any().any()

    grid_metric_df.to_csv(
        OUTPUT_DIR/"grid_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )
    grid_mean_metric_df.to_csv(
        OUTPUT_DIR/"grid_mean_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    assert debug_run_count+debug_load_count==debug_expected_sonexpernumbers
    print(f"<<<- Now [wolf_grid_exper] finished, RUN={debug_run_count}, LOAD={debug_load_count}, TOTAL={debug_count__}/{debug_expected_sonexpernumbers} ->>>: ",datetime.now().strftime("%H:%M:%S"))

# --------- 后处理部分 ----------
# 前面的实验已经确定了各算法的最优参数
RAW_RESULT_DIRS={
    "otsu":ROOT/"results"/"otsu",
    "sauvola":ROOT/"results"/"sauvola"/"w47_k0.2_R128",
    "wolf":ROOT/"results"/"wolf"/"w31_k0.35",
}
def remove_small_components_exper(
        method:str,
        min_area:int,
        connectivity_type=8,
):
    """
    对指定算法的原始二值化结果进行小连通域去除
    保存处理后的二值图，返回输出目录
    """
    print(f"rsce(method={method},min_area={min_area}) start: ",datetime.now().strftime("%H:%M:%S"))
    assert method in RAW_RESULT_DIRS
    INPUT_DIR=RAW_RESULT_DIRS[method]/"image"
    OUTPUT_DIR=(
        ROOT/"results"/"postprocess"
        /"remove_small_components"
        /method/f"area{min_area}"
    )
    IMAGE_DIR=OUTPUT_DIR/"image"
    IMAGE_DIR.mkdir(parents=True,exist_ok=True)
    for image_id in image_ids:
        # 读取各算法直接得到的二值图
        binary_filename=f"DIBCO2017_{method}_binary_{image_id:03d}.png"
        binary_image=cv2.imread(
            str(INPUT_DIR/binary_filename),
            cv2.IMREAD_GRAYSCALE,
        )
        # 小连通域去除
        result=pp.remove_small_components(
            binary_image=binary_image,
            min_area=min_area,
            connectivity_type=connectivity_type,
        )
        cv2.imwrite(
            str(IMAGE_DIR/binary_filename),
            result,
        )

    print(f"rsce(method={method},min_area={min_area}) finished: ",datetime.now().strftime("%H:%M:%S"))
    return OUTPUT_DIR

def remove_small_components_grid_exper():
    """
    针对最小连通域min_area的选参对比试验
    """
    OUTPUT_DIR=(
        ROOT/"results"/"postprocess"
        /"remove_small_components"
    )
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)

    methods=["otsu","sauvola","wolf"]
    min_areas=[1,2,5,10,17,26,37,50]
    connectivity_type=8

    all_metrics_dfs=[]
    all_mean_metrics_dfs=[]

    debug_expected_count=len(methods)*len(min_areas)
    debug_run_count=0
    debug_load_count=0
    for method in methods:
        for min_area in min_areas:
            if min_area==1: #实际上是直接用方法输出结果的原图
                exper_dir=RAW_RESULT_DIRS[method]
                debug_action="RAW"
                debug_load_count+=1
            else:
                exper_dir=OUTPUT_DIR/method/f"area{min_area}"

                files_need_check=[
                    exper_dir/"metric_records.csv",
                    exper_dir/"mean_metrics.csv",
                ]
                finished_check=all(
                    path.is_file()
                    for path in files_need_check
                )
                image_finished_check=all(
                    (
                        exper_dir/"image"
                        /f"DIBCO2017_{method}_binary_{image_id:03d}.png"
                    ).is_file()
                    for image_id in image_ids
                )
                if finished_check and image_finished_check:
                    debug_action="LOAD"
                    debug_load_count+=1
                else:
                    debug_action="RUN"
                    debug_run_count+=1

                    exper_dir=remove_small_components_exper(
                        method=method,
                        min_area=min_area,
                        connectivity_type=connectivity_type
                    )
                    eval_exper(
                        output_dir=exper_dir,
                        method=method,
                        save_errormap=True,
                    )

            metrics_df=pd.read_csv(
                exper_dir/"metric_records.csv"
            )

            mean_metrics_df=pd.read_csv(
                exper_dir/"mean_metrics.csv"
            )
            assert len(metrics_df)==len(image_ids)
            assert set(metrics_df["image_id"])==set(image_ids)
            assert len(mean_metrics_df)==1
            metrics_df_padded=metrics_df.assign(
                method=method,
                min_area=min_area,
                connectivity_type=connectivity_type,
            )
            mean_metrics_df_padded=mean_metrics_df.assign(
                method=method,
                min_area=min_area,
                connectivity_type=connectivity_type,
            )
            all_metrics_dfs.append(metrics_df_padded)
            all_mean_metrics_dfs.append(mean_metrics_df_padded)

            count=debug_run_count+debug_load_count
            print(
                f"[{debug_action}] "
                f"method={method}, min_area={min_area}, "
                f"{count}/{debug_expected_count}"
            )

    grid_metrics_df=pd.concat(
        all_metrics_dfs,
        axis=0,
        ignore_index=True,
    )
    grid_mean_metrics_df=pd.concat(
        all_mean_metrics_dfs,
        axis=0,
        ignore_index=True,
    )
    assert len(grid_metrics_df)==(
        len(methods)*len(min_areas)*len(image_ids)
    )
    assert len(grid_mean_metrics_df)==(
        len(methods)*len(min_areas)
    )
    assert not grid_metrics_df.duplicated(
    subset=["method","min_area","image_id"]
    ).any()
    assert not grid_mean_metrics_df.duplicated(
        subset=["method","min_area"]
    ).any()
    assert not grid_metrics_df.isna().any().any()
    assert not grid_mean_metrics_df.isna().any().any()

    #计算同一min_area下不同算法视为一组的指标均值
    columns=[
        "precision",
        "recall",
        "f_measure",
        "psnr",
        "drd",
    ]
    area_mean_metrics_df=(
        grid_mean_metrics_df
        .groupby("min_area",as_index=False)[columns]
        .mean()
    )
    assert len(area_mean_metrics_df)==len(min_areas)

    # 顺便统计前后指标差值
    diff_columns=[
        "fp","fn","f_measure","psnr","drd",
    ]
    raw_df=grid_metrics_df.loc[
        grid_metrics_df["min_area"]==1,
        ["method","image_id"]+diff_columns
    ].copy()
    grid_metrics_df=grid_metrics_df.merge(
        raw_df,
        on=["method","image_id"],
        how="left",
        suffixes=("","_raw"),
        validate="many_to_one",
    )
    for column in diff_columns:
        grid_metrics_df[f"delta_{column}"]=(
            grid_metrics_df[column]-grid_metrics_df[f"{column}_raw"]
        )

    grid_metrics_df.to_csv(
        OUTPUT_DIR/"grid_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )
    grid_mean_metrics_df.to_csv(
        OUTPUT_DIR/"grid_mean_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )
    area_mean_metrics_df.to_csv(
        OUTPUT_DIR/"area_mean_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    assert debug_run_count+debug_load_count==debug_expected_count
        

def main():

    # Attention!下面是各阶段的函数调用，请根据需要注释掉无关函数调用减少资源消耗
    load_data()
# #---------------------------------------------
#     # 绘制原始图片
#     initial_hist_view()
# #---------------------------------------------
#     # Otsu
#     thresholds_array,variances_matrix=otsu_exper()
#     otsu_view(thresholds_array,variances_matrix)
#     eval_exper(
#         output_dir=ROOT/"results"/"otsu",
#         method="otsu",
#     )
# #---------------------------------------------
#     # Sauvola 初始单组实验
#     sauvola_out_dir=sauvola_exper(
#         w_size=31,
#         k=0.2,
#         R=128
#     )
#     sauvola_view(sauvola_out_dir)
#     eval_exper(
#         output_dir=sauvola_out_dir,
#         method="sauvola",
#     )

#     # Sauvola 多组参数实验及统计评估
#     sauvola_grid_exper()

#     # # Sauvola 实验补做(记得注释掉多余实验)
#     # sauvola_grid_exper(
#     #     run_w_sizes=[55,63],
#     # )
# #---------------------------------------------
#     # Wolf 单组参数实验
#     wolf_out_dir=wolf_exper(
#         w_size=47,
#         k=0.20,
#         save_local_statistics=True,
#     )
#     wolf_view(
#         output_dir=wolf_out_dir,
#         draw_local_statistics=True,
#     )
#     eval_exper(
#         output_dir=wolf_out_dir,
#         method="wolf",
#     )

    # # Wolf 多组参数实验
    # wolf_grid_exper()

#---------------------------------------------------
    # 后处理
    # 最小连通域
    remove_small_components_grid_exper()

if __name__=="__main__":
    main()

# CSU DIP Group14