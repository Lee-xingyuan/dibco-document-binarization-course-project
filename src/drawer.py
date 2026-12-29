import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd

def draw_three_image(images,titles,save_path,sharex=True,sharey=True,axissetting="on",interpolationsetting="auto",layoutsetting="constrained",Hnumber=1,Wnumber=3):
    """
    输出三联图，使用plt实现
    约定images中三维表示RGB图像；二维表示灰度图
    """
    fig,axes=plt.subplots(
        Hnumber,Wnumber,
        figsize=(15,4),
        sharex=sharex,
        sharey=sharey,
        layout=layoutsetting,
    )
    axes = np.asarray(axes).ravel()
    for ax,d,t in zip(axes,images,titles):
        if d.ndim==2: #约定2维表示灰度图
            ax.imshow(
                d,
                cmap="gray",
                vmin=0,vmax=255,
                interpolation=interpolationsetting
            )
        else:
            ax.imshow(
                d,
                interpolation=interpolationsetting
            )
        ax.set_title(t)
        ax.axis(axissetting)
    fig.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)

    return 

def draw_three_hist(datas,titles,save_path,xlabel,ylabel,x=np.arange(256),xlimL=-0.5,xlimR=255.5,sharex=True,sharey=True,axissetting="on",interpolationsetting="auto",layoutsetting="constrained",Hnumber=1,Wnumber=3):
    """
    输出三联直方图，plt实现
    约定datas中均为一维数组
    """
    fig,axes=plt.subplots(
        Hnumber,Wnumber,
        figsize=(15,4),
        sharex=sharex,
        sharey=sharey,
        layout=layoutsetting,
    )
    axes = np.asarray(axes).ravel()
    for ax,d,t in zip(axes,datas,titles):
        ax.bar(x,d,width=1.0)
        ax.set_title(t)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_xlim(xlimL,xlimR)
    fig.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(fig)

def special_draw_hist_and_variances_for_threshold(image_id,hist,threshold,variances,save_path_parent):
    fig,(ax_hist,ax_var)=plt.subplots( #左图灰度直方图，右图类间方差
        1,2,
        figsize=(12,4),
        layout="constrained",
    )
    x=np.arange(256)

    ax_hist.bar(
        x,
        hist,
        width=1.0,
        color="#4472C4",
        alpha=0.85,#透明度
    )
    ax_hist.set_title("Gray Histogram")
    ax_hist.set_xlabel("Gray Level")
    ax_hist.set_ylabel("Probability")
    ax_hist.set_xlim(-0.5,255.5)
    ax_hist.axvline( #绘制阈值线
        x=threshold,
        color="#D62728",
        linestyle="--",
        linewidth=1.8,
        label=f"T = {threshold}",
    )
    ax_hist.legend()

    ax_var.plot(
        x,
        variances,
        color="#4472C4",
        linewidth=2,
    )
    ax_var.set_title("Between-class Variance")
    ax_var.set_xlabel("Threshold")
    ax_var.set_ylabel(r"$\sigma_B^2$")
    ax_var.set_xlim(-0.5,255.5)
    ax_var.scatter(
        threshold,
        variances[threshold],
        color="#D62728",
        s=55,
        zorder=5,
    )
    ax_var.axvline(
        threshold,
        color="#D62728",
        linestyle="--",
        linewidth=1.5,
    )
    ax_var.set_ylim(0,variances.max()*1.15)
    ax_var.grid(
        True,
        linestyle="--",
        alpha=0.25,
    )

    fig.suptitle(
        f"DIBCO 2017 - Image {image_id:03d}",
        fontsize=14,
    )
    filename=f"DIBCO2017_threshold_{image_id:03d}.png"
    save_path=save_path_parent/filename
    fig.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )
    plt.close(fig)

def save_csv(data,save_path,index=False,encoding="utf-8-sig"):
    """
    将data以csv格式存储
    """
    df=pd.DataFrame(data)
    df.to_csv(
        save_path,
        index=index,
        encoding=encoding,
    )

    return df

def special_draw_local_statistics(
        mean_matrix,
        std_matrix,
        threshold_matrix,
        image_id,
        method_title, #这个参数传入要严格按照形如"Sauvola(w={w_size},k={k:g},R={R:g})"的格式
        save_path,
):
    """
    用来绘制局部统计量可视化图的函数
    绘制包括局部mean、std、threshold
    """
    fig,axes=plt.subplots(
        1,3,
        figsize=(16,5),
        sharex=True,
        sharey=True,
        layout="constrained"
    )
    #绘制局部均值图
    im_mean=axes[0].imshow(
        mean_matrix,
        cmap="gray",
        vmin=0,
        vmax=255,
        interpolation="nearest",
    )
    axes[0].set_title("Local Mean")
    fig.colorbar( #设置颜色条，告诉观众颜色和数值对应关系
        im_mean,
        ax=axes[0],
        orientation="horizontal",
        shrink=0.85, #长度比例
        pad=0.05,
    )

    # local std
    im_std=axes[1].imshow(
        std_matrix,
        cmap="viridis",
        vmin=0,
        vmax=128,
        interpolation="nearest",
    )
    axes[1].set_title("Local Std")
    fig.colorbar( #设置颜色条，告诉观众颜色和数值对应关系
        im_std,
        ax=axes[1],
        orientation="horizontal",
        shrink=0.85, #长度比例
        pad=0.05,
    )

    #local threshold
    im_threshold=axes[2].imshow(
        threshold_matrix,
        cmap="gray",
        vmin=0,
        vmax=255,
        interpolation="nearest",
    )
    axes[2].set_title("Local Threshold")
    fig.colorbar( #设置颜色条，告诉观众颜色和数值对应关系
        im_threshold,
        ax=axes[2],
        orientation="horizontal",
        shrink=0.85, #长度比例
        pad=0.05,
    )

    fig.suptitle( #总标题
        f"DIBCO2017 - Image{image_id:03d} | "
        f"{method_title}",
        fontsize=14
    )

    fig.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )
    plt.close(fig)