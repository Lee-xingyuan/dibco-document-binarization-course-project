import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def otsu_information(norm_hist):
    """
    输入单个归一化后的直方图，输出最优阈值和类间方差情况
    """
    w_presum=np.cumsum(norm_hist)
    w_sufsum=np.cumsum(norm_hist[::-1])[::-1]
    indexarr=np.arange(256)
    fenzi=indexarr*norm_hist
    fenzi_presum=np.cumsum(fenzi)
    fenzi_sufsum=np.cumsum(fenzi[::-1])[::-1]

    pre_notzero=(w_presum>0)&(w_presum<=1)
    suf_notzero=(w_sufsum>0)&(w_sufsum<=1)
    mu_0=np.zeros_like(norm_hist,dtype=np.float64)
    mu_1=np.zeros_like(norm_hist,dtype=np.float64)
    mu_0[pre_notzero]=fenzi_presum[pre_notzero]/w_presum[pre_notzero]
    mu_1[suf_notzero]=fenzi_sufsum[suf_notzero]/w_sufsum[suf_notzero]
    ro=np.zeros_like(norm_hist,dtype=np.float64)

    for i in range(len(norm_hist)-1):
        ro[i]=w_presum[i]*w_sufsum[i+1]*((mu_0[i]-mu_1[i+1])**2)

    lim=np.argmax(ro)
    
    return (lim,ro)

def make_binary(gray,lim):
    """
    输入单个灰度图和阈值，输出二值化后的图像
    """
    result=np.where(gray<=lim,0,255)
    
    return result.astype(np.uint8)
    
