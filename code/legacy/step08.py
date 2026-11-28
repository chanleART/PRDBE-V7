import os
import numpy as np
import nibabel as nib
from nibabel.processing import resample_from_to
from nilearn import datasets
from ripser import ripser
import csv
import matplotlib.pyplot as plt

# ========== 路径 ==========
PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.environ.get("PRDBE_DATA_DIR", os.path.join(PACKAGE_ROOT, "data"))
data_dir = os.path.join(DATA_DIR, "dual_brain_ds004103")
brainA_file = sorted([f for f in os.listdir(data_dir) if 's11A' in f and f.endswith('_bold.nii')])[0]
brainB_file = sorted([f for f in os.listdir(data_dir) if 's11B' in f and f.endswith('_bold.nii')])[0]
events_file = sorted([f for f in os.listdir(data_dir) if 's11A' in f and f.endswith('_events.tsv')])[0]

brainA_path = os.path.join(data_dir, brainA_file)
brainB_path = os.path.join(data_dir, brainB_file)
events_path = os.path.join(data_dir, events_file)
TR = 2.0

# ========== 1. 图谱准备 ==========
print("加载 Harvard-Oxford 48 区皮质图谱...")
atlas = datasets.fetch_atlas_harvard_oxford('cort-maxprob-thr25-2mm')
atlas_img = atlas.maps
atlas_data_raw = np.squeeze(np.asarray(atlas_img.dataobj))
atlas_3d_img = nib.Nifti1Image(atlas_data_raw.astype(np.float32), atlas_img.affine)

# 封装函数：针对不同的参考影像重采样图谱
def get_resampled_atlas(ref_path):
    ref_img = nib.load(ref_path)
    # 提取 3D reference volume
    ref_3d_img = nib.Nifti1Image(ref_img.get_fdata()[..., 0], ref_img.affine)
    # 重采样图谱
    resampled = resample_from_to(atlas_3d_img, ref_3d_img, order=0)
    return resampled.get_fdata().astype(int)

# ========== 2. 提取脑区时间序列 ==========
def extract_roi_ts(img_path, atlas_data):
    img = nib.load(img_path)
    data = img.get_fdata()
    nt = data.shape[-1]
    labels = np.unique(atlas_data)
    labels = labels[labels > 0].astype(int)
    ts_list = []
    
    for lbl in labels:
        mask = atlas_data == lbl
        if np.sum(mask) < 20: continue
        roi_data = data[mask, :]
        if roi_data.ndim == 1: roi_data = roi_data[np.newaxis, :]
        ts_list.append(np.mean(roi_data, axis=0))
        
    ts = np.column_stack(ts_list)
    # 标准化
    ts = (ts - np.mean(ts, axis=0)) / (np.std(ts, axis=0) + 1e-8)
    return ts

print("\n正在对齐脑 A 的图谱并提取时间序列...")
atlas_A = get_resampled_atlas(brainA_path)
ts_A = extract_roi_ts(brainA_path, atlas_A)

print("正在对齐脑 B 的图谱并提取时间序列...")
atlas_B = get_resampled_atlas(brainB_path)
ts_B = extract_roi_ts(brainB_path, atlas_B)

nt = min(ts_A.shape[0], ts_B.shape[0])
ts_A, ts_B = ts_A[:nt], ts_B[:nt]
ts_joint = np.hstack([ts_A, ts_B])
print(f"  脑A节点数: {ts_A.shape[1]}, 脑B节点数: {ts_B.shape[1]}, 总时间点: {nt}")

# ========== 3. 拓扑计算 ==========
win_size = 15   # fMRI 信号慢，拉长到 30 秒窗口
step_size = 2   # 步长 4 秒

def compute_beta1(ts_window):
    corr = np.corrcoef(ts_window.T)
    dist = 1 - np.abs(corr)
    np.fill_diagonal(dist, 0)
    dist[dist > 0.6] = 0.6  
    res = ripser(dist, distance_matrix=True, maxdim=1)
    h1 = res['dgms'][1]
    if len(h1) == 0: return 0.0
    life = h1[:, 1] - h1[:, 0]
    life = life[np.isfinite(life)]
    return np.sum(life)

print("\n计算滑动窗口拓扑...")
n_wins = (nt - win_size) // step_size
A_A, A_B, A_joint = np.zeros(n_wins), np.zeros(n_wins), np.zeros(n_wins)
t_axis = np.arange(n_wins) * step_size * TR + (win_size * TR / 2)

for i in range(n_wins):
    s = i * step_size
    e = s + win_size
    A_A[i] = compute_beta1(ts_A[s:e])
    A_B[i] = compute_beta1(ts_B[s:e])
    A_joint[i] = compute_beta1(ts_joint[s:e])

delta_A = A_joint - (A_A + A_B)
print(f"诊断信息: A_A最大值={np.max(A_A):.2f}, A_B最大值={np.max(A_B):.2f}, 超脑最大值={np.max(A_joint):.2f}")
print(f"诊断信息: ΔA_inter 最大值={np.max(delta_A):.2f}, 最小值={np.min(delta_A):.2f}")

# ========== 4. 事件对齐 ==========
double_coop, mixed, double_defect = [], [], []
with open(events_path, 'r') as f:
    reader = csv.DictReader(f, delimiter='\t')
    for row in reader:
        try:
            dec_time = float(row['DecEndS1'])
            rwA = float(row['rwPA_rewardToPa_'])
            rwB = float(row['rwPB'])
            if rwA > 0 and rwB > 0: double_coop.append(dec_time)
            elif (rwA == 0 and rwB > 0) or (rwA > 0 and rwB == 0): mixed.append(dec_time)
            elif rwA <= 0 and rwB <= 0: double_defect.append(dec_time)
        except: pass

print(f"\n事件分类: 双合作 {len(double_coop)} 次, 单边背叛 {len(mixed)} 次, 双背叛 {len(double_defect)} 次")

win_before, win_after = 5, 7
lag_axis = (np.arange(win_before + win_after + 1) - win_before) * TR

def epoch_average(event_times, signal, t_axis, wb, wa):
    epochs = []
    for et in event_times:
        idx = np.argmin(np.abs(t_axis - et))
        s = idx - wb
        e = idx + wa + 1
        # 边界容错
        if s < 0:
            s = 0
            e = wb + wa + 1
        if e > len(signal):
            e = len(signal)
            s = max(0, e - (wb + wa + 1))
            
        if s >= 0 and e <= len(signal):
            epochs.append(signal[s:e])
            
    if len(epochs) == 0:
        return None, None, 0
    
    epochs = np.array(epochs)
    mean = np.mean(epochs, axis=0)
    sem = np.std(epochs, axis=0) / np.sqrt(len(epochs))
    return mean, sem, len(epochs)

m_coop, s_coop, n_c = epoch_average(double_coop, delta_A, t_axis, win_before, win_after)
m_mix, s_mix, n_m = epoch_average(mixed, delta_A, t_axis, win_before, win_after)
m_def, s_def, n_d = epoch_average(double_defect, delta_A, t_axis, win_before, win_after)

# ========== 5. 绘图 ==========
print("\n正在生成图像...")
fig, ax = plt.subplots(figsize=(11, 6.2))

if m_coop is not None:
    ax.plot(lag_axis, m_coop, color='#2ca02c', linewidth=2.5, label=f'Mutual cooperation (n={n_c})')
    ax.fill_between(lag_axis, m_coop-s_coop, m_coop+s_coop, color='#2ca02c', alpha=0.15)
if m_mix is not None:
    ax.plot(lag_axis, m_mix, color='#d62728', linewidth=2.5, label=f'Unilateral defection (n={n_m})')
    ax.fill_between(lag_axis, m_mix-s_mix, m_mix+s_mix, color='#d62728', alpha=0.15)
if m_def is not None:
    ax.plot(lag_axis, m_def, color='#9467bd', linewidth=2.5, label=f'Mutual defection (n={n_d})')
    ax.fill_between(lag_axis, m_def-s_def, m_def+s_def, color='#9467bd', alpha=0.15)

ax.axvline(0, color='gray', linestyle='--', linewidth=1.2)
ax.axhline(0, color='gray', linewidth=0.8)
ax.set_xlabel('Time relative to decision (s)')
ax.set_ylabel('Topological Emergence ΔA_inter(t)')
ax.set_title('Shared Topological Field Dynamics by Decision Outcome')
ax.legend(loc='upper right')
ax.grid(True, linestyle='-', alpha=0.25)

out_fig = os.path.join(data_dir, "v7_topological_emergence_fixed.png")
plt.savefig(out_fig, dpi=300, bbox_inches='tight')
print(f"✅ 图已保存至: {out_fig}")

plt.show()