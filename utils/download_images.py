# -*- coding: utf-8 -*-
"""
Image Downloader using icrawler.
用于从互联网下载烟火、烟雾和正常场景的图片。

Features:
- 使用 BingImageCrawler 抓取图片（相对稳定，适合批量下载）。
- 自动创建分类目录 (fire, smoke, normal)。
- 支持多线程下载。
- 自动跳过下载错误。
"""

import os
import shutil
from icrawler.builtin import BingImageCrawler

def download_images_task(save_path, keywords, total_count=200):
    """
    为指定分类下载图片，支持多个关键词轮换下载。
    
    Args:
        save_path (str): 保存路径
        keywords (list): 关键词列表
        total_count (int): 总共需要下载的数量
    """
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    
    count_per_keyword = total_count // len(keywords)
    
    for kw in keywords:
        print(f"\n[Task] Downloading '{kw}' into '{save_path}' (Max: {count_per_keyword})...")
        
        # 使用 BingImageCrawler，因为它不需要 API Key，且相对稳定
        crawler = BingImageCrawler(
            downloader_threads=4,
            storage={'root_dir': save_path}
        )
        
        # 开始爬取
        crawler.crawl(
            keyword=kw, 
            filters=None, 
            offset=0, 
            max_num=count_per_keyword,
            min_size=(200, 200),
            file_idx_offset='auto'
        )

def main():
    base_dir = r"d:\AIModel\img"
    
    # 定义任务清单
    # 格式: (目录名, [关键词列表], 总下载数)
    tasks = [
        (
            "fire", 
            ["fire", "forest fire", "building fire", "flame"], 
            300 # 增加正样本数量
        ),
        (
            "smoke", 
            ["smoke", "black smoke", "white smoke", "factory smoke"], 
            300 # 增加正样本数量
        ),
        (
            "normal", 
            [
                # 常规背景
                "forest", "city street", "office", "nature landscape",
                # 难例挖掘 (Hard Negative Mining)：容易混淆成火的红色/橙色物体
                "red clothes person", "people wearing red jacket", 
                "cherry blossoms", "pink flowers", 
                "sunset", "red sunset sky", 
                "red car", "red lanterns", "autumn leaves",
                # 难例挖掘：容易混淆成烟的物体
                "clouds", "foggy street", "mist", "steam"
            ], 
            600 # 大幅增加负样本数量，特别是难例
        )
    ]

    print(f"Starting image download to: {base_dir}")
    
    for folder, kws, count in tasks:
        full_path = os.path.join(base_dir, folder)
        download_images_task(full_path, kws, count)

if __name__ == "__main__":
    try:
        main()
        print("\nAll downloads completed successfully.")
    except Exception as e:
        print(f"\nAn error occurred: {e}")
