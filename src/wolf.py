import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd
from datetime import datetime

import sauvola #wolf基本由sauvola优化而来，很多函数可以重复利用

def wolf_threshold(mean_matrix,std_matrix,k,M,s_max):
    """
    输入局部均值矩阵、局部标准差矩阵、
    参数k、全图最小灰度值M、最大局部标准差s_max
    返回wolf局部阈值矩阵
    """
    assert mean_matrix.shape==std_matrix.shape
    assert k>=0
    assert s_max>0 #这里约定不能处理完全没有灰度变化的极端图像!

    threshold_matrix=mean_matrix+k*(mean_matrix-M)*(std_matrix/s_max-1)
    return threshold_matrix

def wolf(gray,w_size,k):
    """
    输入灰度图、窗口大小、参数k
    返回局部均值矩阵、局部标准差矩阵、局部阈值矩阵、全图最小灰度值M、最大局部标准差s_max
    """
    jf,jf_sq=sauvola.get_jifen_image(gray)

    assert w_size%2==1
    mean_matrix,std_matrix=sauvola.get_local_mean_and_std(
        jf=jf,
        jf_sq=jf_sq,
        w_size=w_size,
    )

    M=float(np.min(gray))
    s_max=float(np.max(std_matrix))

    threshold_matrix=wolf_threshold(
        mean_matrix=mean_matrix,
        std_matrix=std_matrix,
        k=k,
        M=M,
        s_max=s_max,
    )

    return (
        mean_matrix,
        std_matrix,
        threshold_matrix,
        M,
        s_max,
    )

def make_binary(gray,threshold_matrix):
    """
    输出二值化图像
    """
    return sauvola.make_binary(gray,threshold_matrix)
