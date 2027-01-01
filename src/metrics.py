import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd

def get_confusion_mask(pred,gt):
    """
    输入2个2维矩阵
    输出混淆矩阵掩码字典
    """
    pred_fg_mask=pred==0 #前景掩码
    gt_fg_mask=gt==0
    TP=pred_fg_mask & gt_fg_mask
    FP=pred_fg_mask & (~gt_fg_mask)
    FN=(~pred_fg_mask) & gt_fg_mask
    TN=(~pred_fg_mask) & (~gt_fg_mask)
    return {
        "tp":TP,
        "fp":FP,
        "fn":FN,
        "tn":TN,
    }

def get_confusion_matrix(pred,gt):
    """
    输入2个2维矩阵
    输出TP,FP,FN,TN字典
    """
    confusion_mask_matrix=get_confusion_mask(pred,gt)
    TP=np.count_nonzero(confusion_mask_matrix["tp"])
    FP=np.count_nonzero(confusion_mask_matrix["fp"])
    FN=np.count_nonzero(confusion_mask_matrix["fn"])
    TN=np.count_nonzero(confusion_mask_matrix["tn"])

    res={
        "tp":TP,
        "fp":FP,
        "fn":FN,
        "tn":TN,
    }
    return res

def get_error_imagematrix(pred,gt):
    """
    输入灰度图pred-gt对
    返回RGB分色图数组矩阵(height,width,color)
    tp黑,tn白,fp红,fn蓝
    """
    confusion_mask_matrix=get_confusion_mask(pred,gt)
    tp_mask=confusion_mask_matrix["tp"]
    fp_mask=confusion_mask_matrix["fp"]
    tn_mask=confusion_mask_matrix["tn"]
    fn_mask=confusion_mask_matrix["fn"]
    assert pred.shape == gt.shape
    height,width=pred.shape
    matrix=np.full(
        (height,width,3),
        255,
        dtype=np.uint8
    )
    matrix[tp_mask]=[0,0,0]
    matrix[tn_mask]=[255,255,255]
    matrix[fp_mask]=[220,40,40]
    matrix[fn_mask]=[30,100,220]
    return matrix


def f_measure(TFPN_dict):
    """
    输入tp,fp,fn,tn的字典
    返回精确率precision，召回率recall，f_measure的字典
    """
    tp=TFPN_dict["tp"]
    fp=TFPN_dict["fp"]
    fn=TFPN_dict["fn"]
    tn=TFPN_dict["tn"]
    # 参数过大时可能整页预测为白色，分母为0的指标按0.0记录
    precision=tp/(tp+fp) if tp+fp>0 else 0.0
    recall=tp/(tp+fn) if tp+fn>0 else 0.0
    f1=tp*2.0/(tp*2.0+fp+fn) if tp*2+fp+fn>0 else 0.0
    res={
        "precision":precision,
        "recall":recall,
        "f_measure":f1,
    }
    return res

def psnr(TFPN_dict):
    """
    输入混淆矩阵字典
    用混淆矩阵快速计算psnr值
    特别的，若pred与gt完全一致，返回np.inf
    """
    tp=TFPN_dict["tp"]
    fp=TFPN_dict["fp"]
    fn=TFPN_dict["fn"]
    tn=TFPN_dict["tn"]

    if fp+fn==0:
        return np.inf

    res=np.log10((tp+fp+fn+tn)/(fp+fn))*10.0
    return res

# ---- drd -----
DRD_WEIGHT_SIZE=5 #DIBCO竞赛规定了的参数
NUBN_BLOCK_SIZE=8

def get_drd_weights_matrix():
    """
    返回5*5归一化距离倒数权重矩阵
    """

    LEN=DRD_WEIGHT_SIZE//2

    y,x=np.ogrid[-LEN:LEN+1,-LEN:LEN+1]
    dist=np.sqrt(x**2+y**2) #注意这里用了python的广播机制
    dist_daoshu=np.zeros_like(dist)
    mask=dist!=0
    dist_daoshu[mask]=1.0/dist[mask]
    total=np.sum(dist_daoshu)
    assert total!=0.0
    dist_daoshu_norm=dist_daoshu/total
    return dist_daoshu_norm

def get_nubn_slow(gt): #旧版本
    """
    这是旧版本，采用暴力模拟方式实现
    输入单个gt图像
    返回非均匀图像块数量(8*8)
    """
    height,width=gt.shape
    row_number=height//NUBN_BLOCK_SIZE
    col_num=width//NUBN_BLOCK_SIZE

    count=0
    for i in range(row_number):
        for j in range(col_num): #遍历所有块，这里实际上忽略了不完整块
            block=gt[i*NUBN_BLOCK_SIZE:(i+1)*NUBN_BLOCK_SIZE,j*NUBN_BLOCK_SIZE:(j+1)*NUBN_BLOCK_SIZE]
            if block.min()!=block.max():
                count+=1
    return count

def get_nubn(gt):
    """
    输入单个gt图像
    返回非均匀图像块数量(8*8)
    采用向量化技巧优化计算效率
    """
    height,width=gt.shape
    row_number=height//NUBN_BLOCK_SIZE
    col_num=width//NUBN_BLOCK_SIZE
    valid_gt=gt[:row_number*NUBN_BLOCK_SIZE,:col_num*NUBN_BLOCK_SIZE] #截取完整的部分，不完整部分直接丢掉
    #通过reshape划分为(块间行，块内行，块间列，块内列)，这样就直接划分好了块
    blocks=valid_gt.reshape(
        row_number,
        NUBN_BLOCK_SIZE,
        col_num,
        NUBN_BLOCK_SIZE,
    )
    #取每个块的最值，这里返回的维度是(块间行，块间列)
    block_min=blocks.min(axis=(1,3))
    block_max=blocks.max(axis=(1,3))

    diff_mask=block_min!=block_max
    count=np.count_nonzero(diff_mask)
    return count


def drd_slow(pred,gt): #旧版本
    """
    这是一个旧版本实现
    底层计算采用暴力模拟方式
    """

    error_mask=pred!=gt
    error_pos_y,error_pos_x=np.nonzero(error_mask) #获得所有错误像素的坐标

    LEN=DRD_WEIGHT_SIZE//2
    weight_matrix=get_drd_weights_matrix()

    h,w=gt.shape

    drd_k_sum=0

    for y,x in zip(error_pos_y,error_pos_x):
        center=pred[y,x]
        gt_patch=np.zeros_like(weight_matrix)
        for delt_y in range(-LEN,LEN+1): #完整部分取gt，不完整部分取pred中心错误像素
            for delt_x in range(-LEN,LEN+1):
                new_y=y+delt_y
                new_x=x+delt_x
                if new_y>=0 and new_y<h and new_x>=0 and new_x<w:
                    gt_patch[delt_y+LEN][delt_x+LEN]=gt[new_y][new_x]
                else:
                    gt_patch[delt_y+LEN][delt_x+LEN]=center

        diff_mask=gt_patch!=center #得到当前的patch与错误像素不同的像素的位置mask
        drd_k=np.sum(weight_matrix*diff_mask)
        drd_k_sum+=drd_k

    nubn_number=get_nubn_slow(gt)
    assert nubn_number>0

    return drd_k_sum/nubn_number

def drd(pred,gt):
    """
    计算drd
    采用滤波方法和向量化技巧优化计算效率
    """
    weight_matrix=get_drd_weights_matrix()
    confusion_masks=get_confusion_mask(pred,gt) #错误方式只可能是fp或fn
    fp_mask=confusion_masks["fp"]
    fn_mask=confusion_masks["fn"]
    gt_white=(gt==255).astype(np.uint8) #注意这里实际上把值域变成了{0,1}
    gt_black=(gt==0).astype(np.uint8)

    white_weight=cv2.filter2D(
        gt_white,
        cv2.CV_64F, #可以简单理解为float64
        weight_matrix,
        borderType=cv2.BORDER_CONSTANT, #默认填充0，即边界处不完整时视不完整区域贡献为0；与旧版本实现逻辑一致
    )
    black_weight=cv2.filter2D(
        gt_black,
        cv2.CV_64F, #可以简单理解为float64
        weight_matrix,
        borderType=cv2.BORDER_CONSTANT, #默认填充0，即边界处不完整时视不完整区域贡献为0；与旧版本实现逻辑一致
    )

    fp_drd_sum=np.sum(white_weight[fp_mask])
    fn_drd_sum=np.sum(black_weight[fn_mask])

    drd_sum=fp_drd_sum+fn_drd_sum
    nubn_number=get_nubn(gt)
    assert nubn_number>0
    return drd_sum/nubn_number

# -----

def eval_pair(pred,gt):
    """
    输入pred和gt
    返回单张图片全部评价指标字典
    注意值域只能为{0,255}
    """
    assert pred.ndim == gt.ndim == 2
    assert pred.shape == gt.shape
    assert np.isin(pred, [0, 255]).all()
    assert np.isin(gt, [0, 255]).all()

    confusion_matrix=get_confusion_matrix(pred,gt)
    measure_dict=f_measure(confusion_matrix)
    psnr_sc=psnr(confusion_matrix)
    drd_sc=drd(pred,gt)
    metric_record={
        **confusion_matrix,
        **measure_dict,
        "psnr":psnr_sc,
        "drd":drd_sc,
    }
    return metric_record
