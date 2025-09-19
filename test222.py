import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
import pandas as pd

def validate_rir_file(file_path):
    """验证文件是否是WAV格式的RIR文件"""
    if not os.path.isfile(file_path):
        return False
    
    _, extension = os.path.splitext(file_path)
    if extension.lower() != ".wav":
        return False
    
    return True

def find_rir_files(folder_path):
    """查找文件夹中的所有RIR文件"""
    rir_files = []
    for file in os.listdir(folder_path):
        file_path = os.path.join(folder_path, file)
        if validate_rir_file(file_path):
            rir_files.append(file_path)
    
    return rir_files

def estimate_distance(rir_file, speed_of_sound=343.0):
    """
    估计RIR音频文件中麦克风和扬声器的相对距离
    """
    try:
        # 读取音频文件
        sample_rate, audio_data = wavfile.read(rir_file)
        
        # 如果是立体声，取第一个声道
        if len(audio_data.shape) > 1:
            audio_data = audio_data[:, 0]
        
        # 归一化音频数据
        audio_data = audio_data / np.max(np.abs(audio_data))
        
        # 寻找直达声的峰值（RIR中的第一个显著峰值）
        # 使用动态阈值，基于信号的最大值
        threshold = 0.3 * np.max(np.abs(audio_data))
        
        # 找到所有超过阈值的点
        above_threshold = np.where(np.abs(audio_data) > threshold)[0]
        
        if len(above_threshold) == 0:
            # 如果找不到峰值，尝试降低阈值
            threshold = 0.1 * np.max(np.abs(audio_data))
            above_threshold = np.where(np.abs(audio_data) > threshold)[0]
            if len(above_threshold) == 0:
                return None, None, False
        
        # 第一个超过阈值的点即为直达声的大致位置
        direct_sound_index = above_threshold[0]
        
        # 在附近区域寻找精确峰值
        search_window = min(100, len(audio_data) // 10)
        start_idx = max(0, direct_sound_index - search_window)
        end_idx = min(len(audio_data), direct_sound_index + search_window)
        
        # 在搜索窗口内找到绝对值的最大值
        precise_index = start_idx + np.argmax(np.abs(audio_data[start_idx:end_idx]))
        
        # 计算直达声到达时间(秒)
        direct_sound_time = precise_index / sample_rate
        
        # 计算距离
        distance = direct_sound_time * speed_of_sound
        
        return distance, direct_sound_time, True
        
    except Exception as e:
        print(f"处理文件 {os.path.basename(rir_file)} 时出错: {e}")
        return None, None, False

def process_rir_folder(folder_path, output_csv="rir_distances.csv"):
    """处理文件夹中的所有RIR文件并保存结果"""
    # 检查文件夹是否存在
    if not os.path.exists(folder_path):
        print(f"错误: 文件夹 '{folder_path}' 不存在")
        return None
    
    if not os.path.isdir(folder_path):
        print(f"错误: '{folder_path}' 不是文件夹")
        return None
    
    # 查找所有RIR文件
    rir_files = find_rir_files(folder_path)
    
    if not rir_files:
        print("在指定文件夹中未找到WAV格式的RIR文件")
        return None
    
    print(f"找到 {len(rir_files)} 个RIR文件，开始处理...")
    
    # 存储结果
    results = []
    
    # 处理每个文件
    for i, rir_file in enumerate(rir_files):
        print(f"处理文件 {i+1}/{len(rir_files)}: {os.path.basename(rir_file)}")
        
        distance, direct_time, success = estimate_distance(rir_file)
        
        if success:
            # 对距离和直达声时间进行四舍五入，保留两位小数
            rounded_distance = round(distance, 2)
            rounded_direct_time = round(direct_time, 6)  # 时间保留6位小数
            
            results.append({
                "文件名": os.path.basename(rir_file),
                "距离(米)": rounded_distance,
                "直达声时间(秒)": rounded_direct_time
            })
            print(f"  估计距离: {rounded_distance:.2f} 米, 直达声时间: {rounded_direct_time:.6f} 秒")
        else:
            results.append({
                "文件名": os.path.basename(rir_file),
                "距离(米)": "处理失败",
                "直达声时间(秒)": "处理失败"
            })
            print(f"  处理失败")
    
    # 保存结果到CSV文件
    df = pd.DataFrame(results)
    output_path = os.path.join(folder_path, output_csv)
    df.to_csv(output_path, index=False, encoding='utf-8-sig')
    
    print(f"\n处理完成! 结果已保存到: {output_path}")
    
    # 显示统计信息
    successful = sum(1 for r in results if isinstance(r["距离(米)"], float))
    print(f"成功处理: {successful}/{len(rir_files)} 个文件")
    
    return df

# 主程序
if __name__ == "__main__":
    # 直接指定文件夹路径
    folder_path = "C:\\Users\\lipin\\Desktop\\val_B"
    
    print(f"正在处理文件夹: {folder_path}")
    
    # 处理文件夹中的所有RIR文件
    results_df = process_rir_folder(folder_path)
    
    if results_df is not None:
        # 显示处理结果摘要
        print("\n=== 处理结果摘要 ===")
        print(results_df.to_string(index=False))
    
    print("\n程序执行完毕!")
    input("按Enter键退出...")  # 防止窗口立即关闭