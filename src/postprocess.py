import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd
from datetime import datetime

def remove_small_components(
        binary_image,
        min_area=5,
        connectivity_type=8, # 默认8邻域
):
    """
    输入二值图像{0,255}，删除面积严格小于min_area的前景连通域
    返回处理后的二值图像
    """
    assert binary_image.ndim==2
    assert binary_image.dtype==np.uint8
    assert min_area>=1
    assert connectivity_type in (4,8)
    assert np.isin(binary_image,[0,255]).all()
    # 转换为01二值图像,前景为1
    fore_mask=(binary_image==0).astype(np.uint8)
    # 调用cv库获取联通域信息
    num_labels,labels,stats,_=(
        cv2.connectedComponentsWithStats(
            fore_mask,
            connectivity=connectivity_type
        )
    )
    fore_areas=stats[:,cv2.CC_STAT_AREA] #各连通块大小
    key_to_bool=fore_areas>=min_area
    key_to_bool[0]=False #编号为0的是背景
    bool_map=key_to_bool[labels] #01二值图
    # 恢复(0,255)灰度二值图
    result=np.where(
        bool_map,
        0,
        255,
    ).astype(np.uint8)

    return result


def repair_broken_strokes(
        binary_image,
        kernel_size=3,
        kernel_shape=cv2.MORPH_CROSS,
        iterations=1, #迭代1次
):
    """
    利用形态学闭运算修补断裂笔画
    输入输出均为黑字白底二值图
    """
    assert binary_image.ndim==2
    assert binary_image.dtype==np.uint8
    assert np.isin(binary_image,[0,255]).all()
    assert kernel_size>=3
    assert kernel_size%2==1
    assert iterations>=1

    #反转一下，取前景为1
    fore_mask=(binary_image==0).astype(np.uint8)
    #做膨胀和腐蚀
    kernel=cv2.getStructuringElement(
        kernel_shape,
        (kernel_size,kernel_size),
    )
    pengzhang=cv2.dilate(
        fore_mask,
        kernel,
        iterations=iterations,
    )
    closed=cv2.erode(
        pengzhang,
        kernel,
        iterations=iterations,
    )

    #恢复黑字白底
    result=np.where(
        closed!=0,
        0,
        255,
    ).astype(np.uint8)

    return result
