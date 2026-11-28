import os
import glob
import numpy as np
import matplotlib.pyplot as plt
import scipy.io as sio
from ripser import ripser
from scipy.ndimage import gaussian_filter1d
import warnings

warnings.filterwarnings("ignore")

PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get("PRDBE_DATA_DIR", os.path.join(PACKAGE_ROOT, "data"))
OUT_DIR = os.environ.get("PRDBE_OUTPUT_DIR", os.path.join(PACKAGE_ROOT, "figures"))
os.makedirs(OUT_DIR, exist_ok=True)
data_dir = os.path.join(DATA_DIR, "eeg_binocular")

# ========== 1. 搜索原始 EEG 文件 ==========
search_pattern = os.path.join(data_dir, "**", "*riv_12.mat")
mat_files = glob.glob(search_pattern, recursive=True)

if len(mat_files) == 0:
    print("❌ 糟糕！在整个桌面上都找不到 *riv_12.mat 文件。")
    print("请确认一下你的数据文件夹是不是还在桌面上，或者文件名是不是带有 '_riv_12'。")
    exit()

print(f"✅ 找到了 {len(mat_files)} 个数据文件，开始处理...")

segments_dir1 = []
segments_dir2 = []

for mat_path in mat_files:
    print(f"正在处理: {os.path.basename(mat_path)}")
    try:
        mat_data = sio.loadmat(mat_path)
        fs = float(mat_data['fs'][0, 0])
        latencies = mat_data['latencies']
        epochs_data = mat_data['epochs']
        
        ch_names = [mat_data['chanlocs'][0][i]['labels'][0] for i in range(len(mat_data['chanlocs'][0]))]
        indices = [ch_names.index(ch) for ch in ch_names if ch in ['O1', 'O2', 'Oz', 'PO3', 'PO4', 'Pz']]
        if len(indices) == 0: indices = range(len(ch_names))
        
        # 提取第一个 Epoch
        trial_raw = epochs_data[0]
        while isinstance(trial_raw, np.ndarray) and trial_raw.dtype == object:
            trial_raw = trial_raw.flat[0]
        trial_eeg = trial_raw[indices, :]
        
        # 计算 A(t)
        window_size = int(fs * 1.0)
        step_size = int(fs * 0.25)
        A_t = []
        for i in range(0, trial_eeg.shape[1] - window_size, step_size):
            window = trial_eeg[:, i:i+window_size]
            corr = np.corrcoef(window)
            dist = 1 - np.abs(corr)
            dist[dist > 0.9] = 0.9
            res = ripser(dist, distance_matrix=True, maxdim=1)
            h1 = res['dgms'][1]
            A_t.append(np.sum(h1[:,1] - h1[:,0]) if len(h1) > 0 else 0.0)
        
        A_t = np.array(A_t)
        time_axis = np.arange(len(A_t)) * (step_size / fs)
        epoch_duration = trial_eeg.shape[1] / fs
        
        # 截取事件
        if latencies.shape[0] > 0:
            for s_abs in latencies[0]:
                s_time = (s_abs / fs) % epoch_duration
                mask = (time_axis > s_time - 3) & (time_axis < s_time + 3)
                if np.sum(mask) > 20:
                    segments_dir1.append(A_t[mask])
                    
        if latencies.shape[0] > 1:
            for s_abs in latencies[1]:
                s_time = (s_abs / fs) % epoch_duration
                mask = (time_axis > s_time - 3) & (time_axis < s_time + 3)
                if np.sum(mask) > 20:
                    segments_dir2.append(A_t[mask])
    except Exception as e:
        print(f"跳过该文件，原因: {e}")

# ========== 2. 汇总、平滑与绘图 ==========
if len(segments_dir1) == 0 or len(segments_dir2) == 0:
    print("❌ 虽然有文件，但没截取到有效的事件数据。可能是时间戳对不上。")
    exit()

min_len = min([len(s) for s in segments_dir1 + segments_dir2])
mat1 = np.array([s[:min_len] for s in segments_dir1])
mat2 = np.array([s[:min_len] for s in segments_dir2])

avg_1 = np.mean(mat1, axis=0)
avg_2 = np.mean(mat2, axis=0)
t_align = np.linspace(-3, 3, min_len)

# 深度平滑
smooth_sigma = 10
avg1_s = gaussian_filter1d(avg_1, sigma=smooth_sigma)
avg2_s = gaussian_filter1d(avg_2, sigma=smooth_sigma)

print(f"✅ 成功截取！方向1: {len(segments_dir1)}个，方向2: {len(segments_dir2)}个。正在画图...")

plt.rcParams.update({'font.size': 13, 'axes.spines.top': False, 'axes.spines.right': False})
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.5))

# 相图
dA_1 = np.gradient(avg1_s, t_align)
dA_2 = np.gradient(avg2_s, t_align)
ax1.plot(avg1_s, dA_1, color='#1f77b4', linewidth=2.5, label='Direction 1')
ax1.plot(avg2_s, dA_2, color='#ff7f0e', linewidth=2.5, label='Direction 2')
ax1.axhline(0, color='gray', linestyle='--', alpha=0.6)
ax1.set_xlabel('Topological Strength A(t)')
ax1.set_ylabel('Rate of Change dA/dt')
ax1.set_title('Phase Space Portrait')
ax1.legend()

# 时域图
ax2.plot(t_align, avg1_s, color='#1f77b4', linewidth=3, label='Direction 1')
ax2.plot(t_align, avg2_s, color='#ff7f0e', linewidth=3, label='Direction 2')
ax2.axvline(0, color='black', linestyle='--')
ax2.set_xlabel('Time (s)')
ax2.set_ylabel('A(t)')
ax2.set_title('Macro-Trend')
ax2.legend()
ax2.grid(alpha=0.3)

plt.tight_layout()
out_fig = os.path.join(OUT_DIR, "Fig2_EEG_hysteresis_phase_space.png")
plt.savefig(out_fig, dpi=300)
plt.show()
print(f"✅ 图已保存: {out_fig}")