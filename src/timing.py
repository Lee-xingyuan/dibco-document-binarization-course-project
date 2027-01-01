"""
注意该文件只用作补充计时
所以实际上依赖master做完实验后输出的csv文件，里面有使用的参数信息
timing做实验时直接读取csv里保存的参数组合做对应实验
"""
from pathlib import Path
import time
from datetime import datetime

import cv2
import numpy as np
import pandas as pd

import datasetInit as dsi
import analysis as aly
import drawer as dw

import otsu
import sauvola
import wolf
import postprocess as pp

import master
import test2019

ROOT=Path(__file__).resolve().parent.parent
RESULT_DIR=ROOT/"results"
OUTPUT_DIR=RESULT_DIR/"timing"
METHODS=test2019.METHODS
CLOSING_CONFIGS=master.CLOSING_CONFIGS

SELECTED_SAUVOLA_CONFIG=test2019.SAUVOLA_CONFIG
SELECTED_WOLF_CONFIG=test2019.WOLF_CONFIG
SELECTED_BINARY_CONFIGS={
    "otsu":{},
    "sauvola":SELECTED_SAUVOLA_CONFIG,
    "wolf":SELECTED_WOLF_CONFIG,
}
SELECTED_CLOSING_CONFIG=test2019.CLOSING_CONFIG
SELECTED_AREA_CONFIG=test2019.AREA_CONFIG

def binarize(gray,method,config):
    """
    输入灰度图、方法名称以及参数字典
    返回二值化结果
    """
    if method=="otsu":
        return test2019.binarize(gray,"otsu")
    elif method=="sauvola":
        _,_,threshold_matrix=sauvola.sauvola(
            gray,
            **config,
        )
        return sauvola.make_binary(gray,threshold_matrix)
    elif method=="wolf":
        _,_,threshold_matrix,_,_=wolf.wolf(
            gray,
            **config,
        )
        return wolf.make_binary(gray,threshold_matrix)
    else:
        assert 0

def get_binary_exper_configs():
    """
    获取2017年全部原始二值化实验的参数配置
    """
    all_configs=[]

    #sauvola
    df=pd.read_csv(
        RESULT_DIR/"sauvola"/"grid_mean_metrics.csv"
    )
    params_df=df[ #取对应项
        ["w_size","k","R"]
    ]
    configs=params_df.to_dict(orient="records") #转为dict
    for config in configs:
        all_configs.append(
            {
                "method":"sauvola",
                "config":config,
            }
        )
    #wolf
    df=pd.read_csv(
        RESULT_DIR/"wolf"/"grid_mean_metrics.csv"
    )
    params_df=df[
        ["w_size","k"]
    ]
    configs=params_df.to_dict(orient="records") #转为dict
    for config in configs:
        all_configs.append(
            {
                "method":"wolf",
                "config":config,
            }
        )

    #otsu
    all_configs.append(
        {
            "method":"otsu",
            "config":{},
        }
    )

    return all_configs

def get_postprocess_exper_configs():
    """
    获取2017年在后处理阶段所有有效实验配置，包括对应二值化参数
    """
    stages=[
         "remove_small_components",
        "repair_broken_strokes",
        "closing_then_area",
        "area_then_closing",
    ]
    all_configs=[]
    for stage in stages:
        df=pd.read_csv(
            RESULT_DIR/"postprocess"/stage/"grid_mean_metrics.csv"
        )
        rows=df.to_dict(orient="records")
        for row in rows:
            method=row["method"]
            min_area=row.get("min_area") #使用get若不存在返回none 
            closing_config_name=row.get("config_name")
            if min_area==1 or closing_config_name=="raw": #排除当时实验的原始对照组
                continue
            config=SELECTED_BINARY_CONFIGS[method]
            all_configs.append(
                {
                    "method":method,
                    "config":config,
                    "stage":stage,
                    "min_area":min_area,
                    "closing_config_name":closing_config_name,
                }
            )

    return all_configs


def time_single(
        gray,
        method,
        config,
        #实验类型
        #"raw"
        #"remove_small_components"
        #"repair_broken_strokes"
        #"closing_then_area"
        #"area_then_closing"
        stage="raw", 
        min_area=None,
        closing_config_name=None,
):
    """
    测量单张图片在指定实验参数下的算法耗时
    """
    area_time=0.0
    closing_time=0.0

    t0=time.perf_counter() #高精度计时器，单位秒，起点任意

    binary_image=binarize(
        gray,
        method,
        config,
    )
    t1=time.perf_counter()
    binarize_time=t1-t0

    if stage=="remove_small_components":
        assert min_area!=None
        my_area_config={
            "min_area":min_area,
            "connectivity_type":8
        }
        filtered_image=pp.remove_small_components(binary_image,**my_area_config)
        t2=time.perf_counter()
        area_time=t2-t1
    elif stage=="repair_broken_strokes":
        assert closing_config_name!=None
        my_closing_config=CLOSING_CONFIGS[closing_config_name]
        closing_image=pp.repair_broken_strokes(binary_image,**my_closing_config)
        t2=time.perf_counter()
        closing_time=t2-t1
    elif stage=="closing_then_area":
        assert min_area!=None
        my_area_config={
            "min_area":min_area,
            "connectivity_type":8
        }
        assert closing_config_name!=None
        my_closing_config=CLOSING_CONFIGS[closing_config_name]
        closed_image=pp.repair_broken_strokes(binary_image,**my_closing_config)
        t2=time.perf_counter()
        closing_then_area_image=pp.remove_small_components(closed_image,**my_area_config)
        t3=time.perf_counter()
        closing_time=t2-t1
        area_time=t3-t2
    elif stage=="area_then_closing":
        assert min_area!=None
        my_area_config={
            "min_area":min_area,
            "connectivity_type":8
        }
        assert closing_config_name!=None
        my_closing_config=CLOSING_CONFIGS[closing_config_name]
        areaed_image=pp.remove_small_components(binary_image,**my_area_config)
        t2=time.perf_counter()
        area_then_closing_image=pp.repair_broken_strokes(areaed_image,**my_closing_config)
        t3=time.perf_counter()
        area_time=t2-t1
        closing_time=t3-t2
    elif stage=="raw": #raw
        pass
    else:
        assert 0

    total_time=(
        binarize_time
        +area_time
        +closing_time
    )

    return {
        "binarize_time":binarize_time,
        "area_time":area_time,
        "closing_time":closing_time,
        "total_time":total_time,
    }

def timing_exper(
        year, #实验年份
        pairs_path, #数据集图片路径列表
        all_configs,
):
    """
    批量计时实验函数
    """
    records=[]
    for pair in pairs_path:
        image_id=pair["image_id"]
        _,gray,_=dsi.load_image_pair(
            pair["ori_path"],
            pair["gt_path"],
        )
        for exper_config in all_configs:
            times=time_single(
                gray,
                **exper_config,
            )
            config=exper_config["config"]
            record={
                "year":year,
                "track":pair.get("track","Overall"),
                "image_id":image_id,
                "method":exper_config["method"],
                "stage":exper_config.get("stage","raw"),
                "w_size":config.get("w_size"),
                "k":config.get("k"),
                "R":config.get("R"),
                "min_area":exper_config.get("min_area"),
                "closing_config_name":exper_config.get("closing_config_name"),
                **times,
            }
            records.append(record)

    assert len(records)==len(pairs_path)*len(all_configs)
    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)

    df=dw.save_csv(
        data=records,
        save_path=OUTPUT_DIR/f"timing_{year}_records.csv",
    )

    return df
    

def timing_summary(df,year):
    """
    根据计时记录，按照实验配置分组统计平均耗时
    """
    group_columns=[
        "year",
        "track",
        "method",
        "stage",
        "w_size",
        "k",
        "R",
        "min_area",
        "closing_config_name",
    ]
    if year==2017:
        #2017的track此前已经统一命名为Overall
        pass
    elif year==2019:
        #2019年额外还有track这个变量
        #这里直接复制一份，钦定track=Overall，这样就可以天然按照track分组，其中track分为a,b,all三种情况
        overall_df=df.copy()
        overall_df["track"]="Overall"
        df=pd.concat(
            [df,overall_df],
            ignore_index=True,
        )
        pass
    else:
        assert 0

    summary=df.groupby(
        group_columns,
        dropna=False,
        as_index=False,
        sort=False,
    ).agg(
        image_count=("image_id","size"),
        mean_binarize_time=("binarize_time","mean"),
        mean_area_time=("area_time","mean"),
        mean_closing_time=("closing_time","mean"),
        mean_total_time=("total_time","mean"),
    )
    dw.save_csv(
        data=summary,
        save_path=OUTPUT_DIR/f"timing_{year}_summary.csv",
    )
    return summary

def main():
    
    #获取所有之前用到过的实验参数组合
    all_configs=get_binary_exper_configs()+get_postprocess_exper_configs()

    #2017
    pairs_path_2017=dsi.get_image_pairs_path(
        master.TRAIN_DATA_DIR
    )
    configs_2017=all_configs
    df_2017=timing_exper(
        year=2017,
        pairs_path=pairs_path_2017,
        all_configs=configs_2017,
    )
    summary_2017=timing_summary(
        df=df_2017,
        year=2017,
    )

    #2019
    pairs_path_2019=test2019.get_test_pairs()
    configs_2019=[]
    for method in METHODS: #2019实验参数固定，直接构造
        configs_2019.append(
            {
                "method":method,
                "config":SELECTED_BINARY_CONFIGS[method],
                "stage":"area_then_closing",
                "min_area":SELECTED_AREA_CONFIG["min_area"],
                "closing_config_name":"cross3",
            }
        )
    df_2019=timing_exper(
        year=2019,
        pairs_path=pairs_path_2019,
        all_configs=configs_2019,
    )
    summary_2019=timing_summary(
        df=df_2019,
        year=2019,
    )

    pass

if __name__=="__main__":
    main()