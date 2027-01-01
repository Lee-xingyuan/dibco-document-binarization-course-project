"""
统计额外特征的补充代码
"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from datetime import datetime

import datasetInit as dsi
import analysis as aly
import drawer as dw

import wolf
import test2019

ROOT=Path(__file__).resolve().parent.parent
TRAIN_DATA_DIR=ROOT/"data"/"2017"
OUTPUT_DIR=ROOT/"results"/"page_features"
WOLF_CONFIG=test2019.WOLF_CONFIG

def get_median_stroke_width(fore_mask):
    """
    用文字内部到最近背景的欧氏距离估计笔宽，取局部极大值处直径的中位数。
    最近邻放大2倍，改善细笔画的测量误差
    """
    large_mask=cv2.resize(
        fore_mask,
        None,
        fx=2,
        fy=2,
        interpolation=cv2.INTER_NEAREST, #最近邻插值
    )

    #在四周补一圈背景，避免文字紧贴图片边缘时距离偏大
    distance=cv2.distanceTransform(
        np.pad(large_mask,1),
        cv2.DIST_L2,
        cv2.DIST_MASK_PRECISE,
    )

    #膨胀得到3*3邻域的最大值，等于最大值的前景点当作笔画中心候选
    kernel=np.ones((3,3),dtype=np.uint8)
    local_max=cv2.dilate(distance,kernel)
    center_mask=(distance>0)&(distance==local_max)

    #半径乘2得到直径，再除以放大倍数2，换回原图像素
    return float(np.median(distance[center_mask]))

def get_gt_features(gt):
    """
    按8连通统计GT文字块信息
    """
    fore_mask=(gt==0).astype(np.uint8)
    _,_,stats,_=cv2.connectedComponentsWithStats(
        fore_mask,
        connectivity=8,
    )
    fore_areas=stats[1:,cv2.CC_STAT_AREA] #去掉编号0的背景
    fg_pixels=int(fore_areas.sum())
    small_pixels=int(fore_areas[fore_areas<37].sum()) #面积恰好为37的块保留

    return {
        "gt_fg_pixels":fg_pixels,
        "gt_fg_ratio":fg_pixels/gt.size,
        "gt_cc_count":len(fore_areas),
        "gt_cc_median_area":float(np.median(fore_areas)),
        "gt_lt37_pixels":small_pixels,
        "gt_lt37_pixel_ratio":small_pixels/fg_pixels,
        "gt_median_stroke_width":get_median_stroke_width(fore_mask),
    }

def get_gray_features(gray,gt):
    """
    用GT分离原图的前景、背景灰度，各自归一化后取min作为重叠度返回
    """
    fore_list,back_list=aly.divide_fore_and_back(gray,gt)
    fg_hist=aly.compute_hist(fore_list)/fore_list.size
    bg_hist=aly.compute_hist(back_list)/back_list.size

    return {
        "fg_gray_mean":fore_list.mean(),
        "bg_gray_mean":back_list.mean(),
        "hist_overlap":np.minimum(fg_hist,bg_hist).sum(),
    }

def get_page_features(gray,gt):
    """
    输入单张灰度图和对应GT，返回这一页的几何、灰度及Wolf相关统计量
    """
    assert gray.shape==gt.shape
    assert gt.min()==0 and gt.max()==255,"GT需要同时含有文字和背景"
    height,width=gray.shape

    #复用2019测试时选定的参数，取wolf最后两个返回值
    M,s_max=wolf.wolf(
        gray,
        **WOLF_CONFIG,
    )[-2:]

    return {
        "width":width,
        "height":height,
        "pixels":gray.size,
        **get_gt_features(gt),
        **get_gray_features(gray,gt),
        "wolf_w_size":WOLF_CONFIG["w_size"],
        "M":M,
        "s_max":s_max,
    }

def page_features_exper():
    """
    读取两个年份的原图、GT，统计并保存逐页特征表
    """
    pairs_2017=dsi.get_image_pairs_path(TRAIN_DATA_DIR)
    pairs_2019=test2019.get_test_pairs()

    records=[]
    for year,pairs in [(2017,pairs_2017),(2019,pairs_2019)]:
        assert len(pairs)==20
        for index,pair in enumerate(pairs,start=1):
            image_id=pair["image_id"]
            track=pair.get("track","Overall") #2017没有分track
            _,gray,gt=dsi.load_image_pair(
                pair["ori_path"],
                pair["gt_path"],
            )

            record={
                "year":year,
                "track":track,
                "image_id":image_id,
                **get_page_features(gray,gt),
            }
            records.append(record)
            print(
                f"[{index}/{len(pairs)}] DIBCO{year} "
                f"{track} image_id={image_id} ok:",
                datetime.now().strftime("%H:%M:%S"),
            )

    df=pd.DataFrame(records)
    assert not df.duplicated(["year","track","image_id"]).any()
    assert not df.isna().any().any()

    OUTPUT_DIR.mkdir(parents=True,exist_ok=True)
    dw.save_csv(
        data=df,
        save_path=OUTPUT_DIR/"page_features.csv",
    )
    return df

def page_features_summary(df):
    """
    按年份和track统计各特征的平均值
    中位面积和笔宽先按页求中位数，再对页面求平均
    """
    #2017已经是Overall了，这里只给2019额外统计一次Overall
    overall_df=df[df["year"]==2019].copy()
    overall_df["track"]="Overall"
    all_df=pd.concat(
        [df,overall_df],
        ignore_index=True,
    )

    groups=all_df.groupby(["year","track"],sort=False)
    feature_columns=df.columns.drop(["year","track","image_id","wolf_w_size"])
    summary=groups[list(feature_columns)].mean().add_prefix("mean_")
    summary.insert(0,"image_count",groups.size())
    summary.insert(1,"wolf_w_size",WOLF_CONFIG["w_size"])
    summary=summary.reset_index()

    dw.save_csv(
        data=summary,
        save_path=OUTPUT_DIR/"group_mean_features.csv",
    )
    return summary

def main():
    df=page_features_exper()
    page_features_summary(df)

if __name__=="__main__":
    main()
