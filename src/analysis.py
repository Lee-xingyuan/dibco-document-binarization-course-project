import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def divide_fore_and_back(gray,gt):
    """
    输入原始灰度图和GT灰度图，返回前景序列和背景序列
    """
    gray_list=gray.flatten()
    gt_list=gt.flatten()
    mask=gt_list==255
    fore_list=gray_list[~mask]
    back_list=gray_list[mask]
    return (fore_list,back_list)

def compute_hist(pixels_list):
    """
    输入一维灰度列表，返回各灰度的像素数量列表，下表0~255
    """
    hist=np.bincount(pixels_list,minlength=256)
    return hist

def analyze_image_pairs(gray,gt):
    """
    从原始灰度图、GT对得到前景和背景的直方图数据（各灰度像素数量）
    """
    fore_list,back_list=divide_fore_and_back(gray,gt)
    fore_hist_list=compute_hist(fore_list)
    back_hist_list=compute_hist(back_list)
    res=(
        fore_hist_list,
        back_hist_list,
    )
    return res

def normalize_hist_pairs(fg_hists,bg_hists):
    """
    按照总像素数（前景+背景）归一化前景和背景的直方图
    """
    overall=fg_hists+bg_hists
    total_number=overall.sum(axis=1,keepdims=True)
    fg_norm=fg_hists/total_number
    bg_norm=bg_hists/total_number
    overall_norm=overall/total_number
    return (overall_norm,fg_norm,bg_norm)

def normalize_hist_matrix(hist_matrix):
    """
    将多个hist归一化
    """
    total_number=hist_matrix.sum(axis=1,keepdims=True)
    hist_norm=hist_matrix/total_number
    return hist_norm

def get_single_hist(gray):
    """
    输入单一灰度图，返回普通直方图数据
    """
    gray_list=gray.flatten()
    hist=compute_hist(gray_list)
    return hist

