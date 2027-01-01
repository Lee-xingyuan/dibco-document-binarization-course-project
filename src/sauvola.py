import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd

def get_jifen_image(gray):
    """
    输入单张灰度图
    返回普通积分图和平方积分图(float64类型)
    且对于边缘padding一行和一列0
    """
    gray_float=gray.astype(np.float64)
    gray_float=np.cumsum(gray_float,axis=1) #沿水平方向累加
    gray_float=np.cumsum(gray_float,axis=0) #沿垂直方向累加
    gray_float=np.pad( #padding
        gray_float,
        pad_width=((1,0),(1,0)), #((up,down),(left,right))
        mode="constant", #使用固定常数padding
        constant_values=0,
    )

    gray_float_sq=gray.astype(np.float64)
    gray_float_sq=gray_float_sq**2
    gray_float_sq=np.cumsum(gray_float_sq,axis=1) #沿水平方向累加
    gray_float_sq=np.cumsum(gray_float_sq,axis=0) #沿垂直方向累加
    gray_float_sq=np.pad( #padding
        gray_float_sq,
        pad_width=((1,0),(1,0)), #((up,down),(left,right))
        mode="constant", #使用固定常数padding
        constant_values=0,
    )

    return (gray_float,gray_float_sq)

def get_local_mean_and_std_slow(jf,jf_sq,w_size): #旧版本的局部统计函数
    """
    这是一个旧版本，由暴力模拟计算实现
    输入普通积分图和平方积分图(paded)
    返回局部均值矩阵和局部标准差矩阵(unpaded)
    """
    assert jf.shape == jf_sq.shape
    height_pad,width_pad=jf.shape
    mean_matrix=np.zeros_like(jf)
    std_matrix=np.zeros_like(jf)

    r_len=w_size//2

    for i in range(1,height_pad):
        for j in range(1, width_pad):
            xx=max(1,i-r_len)
            xy=max(1,j-r_len)
            yx=min(height_pad-1,i+r_len)
            yy=min(width_pad-1,j+r_len)
            number=(yx-xx+1)*(yy-xy+1)
            mean_matrix[i][j]=(jf[yx][yy]-jf[xx-1][yy]-jf[yx][xy-1]+jf[xx-1][xy-1])/number
            std_matrix[i][j]=(jf_sq[yx][yy]-jf_sq[xx-1][yy]-jf_sq[yx][xy-1]+jf_sq[xx-1][xy-1])/number-mean_matrix[i][j]**2

    std_matrix=np.sqrt(np.maximum(std_matrix,0))

    mean_matrix=mean_matrix[1:,1:] #把pad的0去掉
    std_matrix=std_matrix[1:,1:]

    return (mean_matrix,std_matrix)


def get_local_mean_and_std(jf,jf_sq,w_size):
    """
    输入普通积分图和平方积分图(paded)
    返回局部均值矩阵和局部标准差矩阵(unpaded)
    相比旧版本做了向量化优化
    """
    assert jf.shape == jf_sq.shape
    assert w_size%2==1

    height_pad,width_pad=jf.shape #需要注意的是，原始积分图对0行0列边界处做了padding
    height=height_pad-1
    width=width_pad-1
    r_len=w_size//2

    mean_matrix=np.zeros(
        (height,width),
        dtype=np.float64,
    )
    std_matrix=np.zeros_like(mean_matrix)

     #列
    cols=np.arange(1,width+1)
    #矩阵前缀和计算用到的列坐标，对不同行完全等价
    xy=np.maximum(1,cols-r_len)
    yy=np.minimum(width,cols+r_len)
    #窗口实际宽度
    window_width=yy-xy+1

    for i in range(1,height+1):
        #前缀和行坐标
        xx=max(1,i-r_len)
        yx=min(height,i+r_len)
        #窗口高度
        window_height=yx-xx+1

        number=window_height*window_width
        row_sum=(jf[yx][yy]-jf[xx-1][yy]-jf[yx][xy-1]+jf[xx-1][xy-1])
        mean_matrix[i-1,:]=row_sum/number #注意因为mean_matrix无padding，所以坐标整体偏移1个单位
        row_sq_sum=(jf_sq[yx][yy]-jf_sq[xx-1][yy]-jf_sq[yx][xy-1]+jf_sq[xx-1][xy-1])
        var_matrix=(row_sq_sum/number-mean_matrix[i-1,:]**2) #方差
        std_matrix[i-1,:]=np.sqrt(np.maximum(var_matrix,0)) #取sqrt得标准差
    
    

    return (mean_matrix,std_matrix)

def sauvola_threshold(mean_matrix,std_matrix,k,R=128):
    """
    输入均值矩阵、标准差矩阵、参数k、参数R(默认=128)
    返回局部阈值矩阵
    """
    assert mean_matrix.shape==std_matrix.shape
    t_matrix=np.zeros_like(mean_matrix)
    assert R>0
    t_matrix=mean_matrix*(1.0+k*(std_matrix/R-1))
    return t_matrix

def sauvola(gray,w_size,k,R=128):
    """
    函数sauvola_threshold的包装版本
    输入灰度图，参数w_size，参数k，参数R(=128)
    返回局部均值矩阵、标准差矩阵、阈值矩阵
    """
    jf,jf_sq=get_jifen_image(gray=gray)
    mean_matrix,std_matrix=get_local_mean_and_std(jf,jf_sq,w_size)
    threshold_matrix=sauvola_threshold(mean_matrix,std_matrix,k,R)
    return (mean_matrix,std_matrix,threshold_matrix)

def make_binary(gray,threshold_matrix):
    """
    输入灰度图和阈值矩阵
    返回二值化图像
    """
    result=np.where(gray<=threshold_matrix,0,255)
    return result.astype(np.uint8)