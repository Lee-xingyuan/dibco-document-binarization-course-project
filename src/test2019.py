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

ROOT=Path(__file__).resolve().parent.parent
TEST_DATA_DIR=ROOT/"data"/"2019"
OUTPUT_DIR=ROOT/"results"/"test2019"
FINAL_2017_DIR=ROOT/"results"/"final_2017"
CROSS_YEAR_DIR=ROOT/"results"/"cross_year"
METHODS=["otsu","sauvola","wolf"]
SAUVOLA_CONFIG={
    "w_size":47,
    "k":0.20,
    "R":128,
}
WOLF_CONFIG={
    "w_size":31,
    "k":0.35
}
AREA_CONFIG={
    "min_area":37,
    "connectivity_type":8,
}
CLOSING_CONFIG={
    "kernel_size":3,
    "kernel_shape":cv2.MORPH_CROSS,
    "iterations":1,
}
METRIC_COLUMNS=[
    "precision",
    "recall",
    "f_measure",
    "psnr",
    "drd",
]

def get_test_pairs():
    """
    返回每对测试图片的字典列表
    每个字典形如:
    {image_id,ori_path,gt_path,track}
    """
    track_dirs={
        "A":TEST_DATA_DIR/"trackA",
        "B":TEST_DATA_DIR/"trackB",
    }
    all_pairs=[]
    for track,data_dir in track_dirs.items():
        pairs=dsi.get_image_pairs_path(
            data_dir,
            gt_suffix="", #2019的测试集gt图片不带_gt后缀
        )
        for pair in pairs:
            pair["track"]=track #标记来自哪个track
            all_pairs.append(pair)

    assert len(all_pairs)==20
    return all_pairs

def binarize(gray:np.ndarray,method:str)->np.ndarray:
    """
    输入单张灰度图和算法名称
    使用2017年实验确定的参数进行二值化
    返回未经后处理的二值图像
    """
    if method=="otsu":
        hist=aly.get_single_hist(gray)
        norm_hist=hist/hist.sum()
        threshold,_=otsu.otsu_information(norm_hist) # (最优阈值，不同阈值的类间方差数组)
        binary_image=otsu.make_binary(gray,threshold)
        return binary_image
        pass
    elif method=="sauvola":
        _,_,threshold_matrix=sauvola.sauvola(
            gray,
            **SAUVOLA_CONFIG, #传入固定的选定参数
        )
        binary_image=sauvola.make_binary(
            gray,
            threshold_matrix,
        )
        return binary_image
        pass
    elif method=="wolf":
        _,_,threshold_matrix,_,_=wolf.wolf(
            gray,
            **WOLF_CONFIG, #同理
        )
        binary_image=wolf.make_binary(
            gray,
            threshold_matrix,
        )
        return binary_image
        pass
    else:
        assert 0

def postprocess(binary_image:np.ndarray)->np.ndarray:
    """
    对二值图进行统一后处理
    先进行最小连通域过滤，再进行闭运算
    返回最终二值图
    """
    filtered_image=pp.remove_small_components(
        binary_image,
        **AREA_CONFIG,
    )
    final_image=pp.repair_broken_strokes(
        filtered_image,
        **CLOSING_CONFIG,
    )
    return final_image

def save_and_eval(
        pred,
        gt,
        image_id,
        track,
        method:str,
):
    """
    输入最终二值图、GT及相关实验信息
    保存最终二值图和误差图
    并返回单条评价记录字典
    """
    method_dir=OUTPUT_DIR/method
    image_dir=method_dir/"image"
    errormap_dir=method_dir/"errormap"
    image_dir.mkdir(parents=True,exist_ok=True)
    errormap_dir.mkdir(parents=True,exist_ok=True)

    # 保存二值图
    binary_filename=(
        f"DIBCO2019_track{track}_{method}_binary_{image_id:03d}.png"
    )
    cv2.imwrite(
        str(image_dir/binary_filename),
        pred,
    )

    #获取一对图片的指标评价(tpfpfntn,precision,recall,f_measure,psnr,drd)
    metric_dict=ms.eval_pair(pred,gt)

    #保存误差图
    error_image_rgb=ms.get_error_imagematrix(
        pred,
        gt,
    )
    error_image_bgr=cv2.cvtColor(
        error_image_rgb,
        cv2.COLOR_RGB2BGR,
    )
    errormap_filename=(
        f"DIBCO2019_track{track}_{method}_errormap_{image_id:03d}.png"
    )
    cv2.imwrite(
        str(errormap_dir/errormap_filename),
        error_image_bgr,
    )

    #加入image_id,track,method信息
    metric_record={
        "image_id":image_id,
        "track":track,
        "method":method,
        **metric_dict,
    }

    return metric_record


def test2019_exper():
    """
    执行DIBCO2019跨年测试
    使用2017年确定的固定参数及统一后处理策略
    保存最终二值图、误差图以及逐图评价指标
    """
    pairs=get_test_pairs()
    metric_records=[]

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    for index,pair in enumerate(pairs,start=1): #取一个从1开始index，用作指示进度
        image_id=pair["image_id"]
        track=pair["track"]
        _,gray,gt=dsi.load_image_pair( #得到测试集灰度图和对应的gt
            pair["ori_path"],
            pair["gt_path"],
        )
        for method in METHODS:
            #对图片做方法处理、评价并记录评价指标
            binary_image=binarize(gray,method)
            final_image=postprocess(binary_image)
            metric_record=save_and_eval(
                pred=final_image,
                gt=gt,
                image_id=image_id,
                track=track,
                method=method,
            )
            metric_records.append(metric_record)
            print(
                f"[{index}/{len(pairs)}] "
                f"Track {track} image_id={image_id} "
                f"method={method} ok:",
                datetime.now().strftime("%H:%M:%S"),
            )

    assert len(metric_records)==len(pairs)*len(METHODS)

    #保存
    df=dw.save_csv(
        data=metric_records,
        save_path=OUTPUT_DIR/"metric_records.csv",
    )

    print("test2019 exper finished: ",datetime.now().strftime("%H:%M:%S"))

    return df

def test2019_summary():
    """
    读取2019年逐图评价记录
    分别统计trackA,trackB,overAll的平均评价指标
    保存并返回汇总结果
    """
    df=pd.read_csv(
        OUTPUT_DIR/"metric_records.csv"
    )

    #按照(track,method)为键，统计METRIC_COLUMNS对应的平均指标
    track_mean_df=df.groupby(
        ["track","method"],
        as_index=False,
    )[METRIC_COLUMNS].mean()
    #同理，计算overall
    overall_mean_df=df.groupby(
        "method",
        as_index=False,
    )[METRIC_COLUMNS].mean()
    overall_mean_df["track"]="Overall" #添加上标记，指示这是overall
    #合并两张汇总表
    mean_metrics_df=pd.concat(
        [
            track_mean_df,
            overall_mean_df,
        ],
        ignore_index=True,
    )

    dw.save_csv(
        data=mean_metrics_df,
        save_path=OUTPUT_DIR/"mean_metrics.csv",
    )

    print("test2019 summary finished: ",datetime.now().strftime("%H:%M:%S"))

    return mean_metrics_df

def cross_year_summary():
    """
    读取2017年最终结果和2019年overall结果
    按算法名称匹配两个年份的平均评价指标
    计算2019年相对于2017年的指标变化
    保存跨年对比结果
    """
    df2017=pd.read_csv(
        FINAL_2017_DIR/"mean_metrics.csv"
    )
    df2019=pd.read_csv(
        OUTPUT_DIR/"mean_metrics.csv"
    )
    CROSS_YEAR_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # 筛选2017信息
    final2017=df2017.loc[
        df2017["stage"]=="final",
        ["method",*METRIC_COLUMNS],
    ].copy()
    test2019=df2019.loc[
        df2019["track"]=="Overall",
        ["method",*METRIC_COLUMNS],
    ].copy()

    data2017=final2017.assign(year=2017)
    data2019=test2019.assign(year=2019)

    #合并，按照算法和年份排列
    mean_df=pd.concat(
        [data2017,data2019],
        ignore_index=True,
    )
    mean_df=mean_df.sort_values(
        by=["method","year"],
    ).reset_index(drop=True)
    mean_df=mean_df[
        ["method","year",*METRIC_COLUMNS]
    ]

    #按照算法名称合并，便于直接计算跨年差值
    merged_df=final2017.merge(
        test2019,
        on="method",
        how="inner",
        suffixes=("_2017","_2019"),
        validate="one_to_one",
    )
    assert len(merged_df)==len(METHODS) #只有3行，对应3个算法
    for column in METRIC_COLUMNS: #计算差值，加入差值列
        merged_df[f"delta_{column}"]=(
            merged_df[f"{column}_2019"]-merged_df[f"{column}_2017"]
        )
    delta_columns=[ #提取差值列名称
        f"delta_{column}"
        for column in METRIC_COLUMNS
    ]
    delta_df=merged_df[ #获得单独的差值表
        ["method",*delta_columns]
    ].copy()

    dw.save_csv(
        data=mean_df,
        save_path=CROSS_YEAR_DIR/"mean_metrics.csv",
    )
    dw.save_csv(
        data=delta_df,
        save_path=CROSS_YEAR_DIR/"delta_metrics.csv"
    )

    print("cross summary finished: ",datetime.now().strftime("%H:%M:%S"))
    return (mean_df,delta_df)
    


def main():

    # #做2019实验测试
    # test2019_exper()

    # #对实验原始结果进行统计(只要保证实验原始结果存在即可)
    # test2019_summary()

    #进一步总合跨年指标数据
    cross_year_summary()

if __name__=="__main__":
    main()



