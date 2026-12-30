import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def cvt_gray(img):
    """
    将BGR图像转为灰度图
    """
    gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    return gray

def cvt_rgb(img):
    """
    将BGR图像转为RGB(Matplotlib按RGB显示)
    """
    rgb=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
    return rgb

def get_image_pairs_path(
        data_dir:Path,
        gt_suffix="_gt",
    ):
    """
    输入绝对路径，得到处理后的ori-gt数据对
    约定data_dir下有Dataset和GT，且两者分别按照x.bmp和x_gt.bmp命名
    """
    ori_dir=data_dir/"Dataset"
    gt_dir=data_dir/"GT"

    filesPaths=list(ori_dir.glob("*.bmp"))
    filesPaths=sorted(filesPaths,key=lambda p:int(p.stem))

    pairs=[]
    for filepath in filesPaths:
        image_id=int(filepath.stem)
        gt_filename=f"{image_id}{gt_suffix}.bmp"
        gt_filepath=gt_dir/gt_filename
        assert gt_filepath.exists() and gt_filepath.is_file(),f"cannot find gt_file for image_id {image_id} !"
        pairs.append({
            "image_id": image_id,
            "ori_path": filepath,
            "gt_path": gt_filepath,
        })
    return pairs

def load_image_pair(ori_path,gt_path):
    """
    从path对得到对应的原始图像、原始图像灰度化、GT图像对
    """
    ori_image=cv2.imread(str(ori_path),cv2.IMREAD_COLOR)
    gt_image=cv2.imread(str(gt_path),cv2.IMREAD_GRAYSCALE) #注意这里是直接以 GRAYSCALE 读取的！

    if ori_image is None or gt_image is None:
        assert 0,f"Wow!ori_image or gt_image is None in {__file__}: load_image_pair !"

    ori_image_RGB=cvt_rgb(ori_image)
    ori_image_GRAY=cvt_gray(ori_image)

    assert np.isin(gt_image,[0,255]).all(),f"gt_image is not in [0,255] :{gt_path} !"
    return (ori_image_RGB,ori_image_GRAY,gt_image)


