import os
import re
import numpy as np
import nibabel as nib
from nibabel.processing import resample_from_to
from nilearn import datasets
from ripser import ripser
import csv
import matplotlib.pyplot as plt

# ========== 路径与参数 ==========
PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get("PRDBE_DATA_DIR", os.path.join(PACKAGE_ROOT, "data"))
OUT_DIR = os.environ.get("PRDBE_OUTPUT_DIR", os.path.join(PACKAGE_ROOT, "figures"))
os.makedirs(OUT_DIR, exist_ok=True)
data_dir = os.path.join(DATA_DIR, "dual_brain_ds004103")
TR = 2.0
win_size = 15    # 30秒窗口
step_size = 2    # 4秒步长
win_before = 3   # 决策前
win_after = 4    # 决策后

# ========== 1. 扫描所有run并配对 ==========
all_files = os.listdir(data_dir)
bold_files = [f for f in all_files if f.endswith('_bold.nii')]
events_files = [f for f in all_files if f.endswith('_events.tsv')]

def get_run_id(filename):
    match = re.search(r'run-(\d+)', filename)
    return match.group(1) if match else None

runs = {}
for f in bold_files:
    rid = get_run_id(f)
    if not rid: continue
    if rid not in runs:
        runs[rid] = {'A': None, 'B': None, 'events': None}
    if 's11A' in f: runs[rid]['A'] = f
    elif 's11B' in f: runs[rid]['B'] = f

for f in events_files:
    rid = get_run_id(f)
    if rid and rid in runs and 's11A' in f:
        runs[rid]['events'] = f

valid_runs = {k: v for k, v in runs.items() if v['A'] and v['B'] and v['events']}
print(f"找到 {len(valid_runs)} 组完整配对run: {list(valid_runs.keys())}")

# ========== 2. 加载原始图谱 ==========
print("\n加载 Harvard-Oxford 48区皮质图谱...")
atlas = datasets.fetch_atlas_harvard_oxford('cort-maxprob-thr25-2mm')
atlas_data_raw = np.squeeze(np.asarray(atlas.maps.dataobj))
atlas_3d_img = nib.Nifti1Image(atlas_data_raw.astype(np.float32), atlas.maps.affine)

# ========== 3. 核心工具函数 ==========
def resample_atlas_to_img(ref_img_path, atlas_3d_img):
    """将图谱重采样对齐到指定功能像的空间"""
    ref_img = nib.load(ref_img_path)
    ref_3d = nib.Nifti1Image(ref_img.get_fdata()[..., 0], ref_img.affine)
    resampled = resample_from_to(atlas_3d_img, ref_3d, order=0)
    return resampled.get_fdata().astype(int)

def extract_roi_ts(img_path, atlas_data):
    img = nib.load(img_path)
    data = img.get_fdata()
    nt = data.shape[-1]
    
    # 只提取图谱中真实存在、且有足够体素的标签
    labels = np.unique(atlas_data)
    labels = labels[labels > 0].astype(int)
    
    ts_list = []
    for lbl in labels:
        mask = atlas_data == lbl
        if np.sum(mask) < 20: 
            continue # 如果脑区太小，直接跳过，千万别补0！
        roi_data = data[mask, :]
        if roi_data.ndim == 1: roi_data = roi_data[np.newaxis, :]
        ts_list.append(np.mean(roi_data, axis=0))
        
    ts = np.column_stack(ts_list)
    # 标准化
    means = np.mean(ts, axis=0)
    stds = np.std(ts, axis=0)
    stds[stds < 1e-6] = 1.0
    ts = (ts - means) / stds
    return ts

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

# ========== 4. 遍历所有run，收集epoch ==========
all_coop, all_mix, all_defect = [], [], []

for run_id, files in valid_runs.items():
    print(f"\n===== 处理 run-{run_id} =====")
    boldA = os.path.join(data_dir, files['A'])
    boldB = os.path.join(data_dir, files['B'])
    evt_path = os.path.join(data_dir, files['events'])
    
    # 【核心修复】分别为脑A和脑B对齐图谱
    atlas_A = resample_atlas_to_img(boldA, atlas_3d_img)
    atlas_B = resample_atlas_to_img(boldB, atlas_3d_img)
    
    ts_A = extract_roi_ts(boldA, atlas_A)
    ts_B = extract_roi_ts(boldB, atlas_B)
    
    nt = min(ts_A.shape[0], ts_B.shape[0])
    ts_A, ts_B = ts_A[:nt], ts_B[:nt]
    ts_joint = np.hstack([ts_A, ts_B])
    
    # 滑动窗口计算
    n_wins = (nt - win_size) // step_size
    if n_wins <= 0:
        print(f"  警告：run-{run_id} 时间点太少，跳过该 run")
        continue
        
    A_A, A_B, A_joint = np.zeros(n_wins), np.zeros(n_wins), np.zeros(n_wins)
    t_axis = np.arange(n_wins) * step_size * TR + (win_size * TR / 2)
    
    for i in range(n_wins):
        s = i * step_size
        e = s + win_size
        A_A[i] = compute_beta1(ts_A[s:e])
        A_B[i] = compute_beta1(ts_B[s:e])
        A_joint[i] = compute_beta1(ts_joint[s:e])
    
    delta_A = A_joint - (A_A + A_B)
    
    # 读取事件
    double_coop, mixed, double_defect = [], [], []
    with open(evt_path, 'r') as f:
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
    
    # 截取epoch（边界自动填充）
    def get_epochs(event_times, signal, t_axis):
        eps = []
        for et in event_times:
            idx = int(np.argmin(np.abs(t_axis - et)))
            s = idx - win_before
            e = idx + win_after + 1
            if s < 0:
                seg = np.pad(signal[0:e], (-s, 0), mode='edge')
            elif e > len(signal):
                seg = np.pad(signal[s:], (0, e - len(signal)), mode='edge')
            else:
                seg = signal[s:e]
            eps.append(seg)
        return eps
    
    all_coop.extend(get_epochs(double_coop, delta_A, t_axis))
    all_mix.extend(get_epochs(mixed, delta_A, t_axis))
    all_defect.extend(get_epochs(double_defect, delta_A, t_axis))
    print(f"  事件数: 双合作{len(double_coop)} 单边{len(mixed)} 双背叛{len(double_defect)}")

# ========== 5. 叠加平均 ==========
n_lag = win_before + win_after + 1
# 修正lag_axis的时间计算，确保与取出的片段严格对齐
lag_axis = (np.arange(n_lag) - win_before) * step_size * TR

def avg_segs(segs):
    if len(segs) < 2: return None, None, 0
    arr = np.array(segs)
    return np.mean(arr, 0), np.std(arr, 0)/np.sqrt(len(arr)), len(arr)

m_coop, s_coop, n_c = avg_segs(all_coop)
m_mix, s_mix, n_m = avg_segs(all_mix)
m_def, s_def, n_d = avg_segs(all_defect)

print(f"\n===== 汇总结果 =====")
print(f"双合作总epoch: {n_c}")
print(f"单边背叛总epoch: {n_m}")
print(f"双背叛总epoch: {n_d}")

# ========== 6. 绘图（排版优化版） ==========
plt.rcParams.update({'font.size': 12, 'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(figsize=(11, 6.2))

# 画线
if m_coop is not None:
    ax.plot(lag_axis, m_coop, color='#2ca02c', linewidth=2.5, label=f'Mutual cooperation (n={n_c})')
    ax.fill_between(lag_axis, m_coop-s_coop, m_coop+s_coop, color='#2ca02c', alpha=0.15)
if m_mix is not None:
    ax.plot(lag_axis, m_mix, color='#d62728', linewidth=2.5, label=f'Unilateral defection (n={n_m})')
    ax.fill_between(lag_axis, m_mix-s_mix, m_mix+s_mix, color='#d62728', alpha=0.15)
if m_def is not None:
    ax.plot(lag_axis, m_def, color='#9467bd', linewidth=2.5, label=f'Mutual defection (n={n_d})')
    ax.fill_between(lag_axis, m_def-s_def, m_def+s_def, color='#9467bd', alpha=0.15)

# 画决策线
ax.axvline(0, color='gray', linestyle='--', linewidth=1.2)
ax.axhline(0, color='gray', linewidth=0.8)

# 【核心修改 1】：将 "Decision moment" 标注放到图表的最底部，并稍微向右偏移一点，避开虚线
y_min, y_max = ax.get_ylim()
ax.text(0.3, y_min + 0.05, 'Decision moment', color='gray', fontsize=10, fontstyle='italic')

# 【核心修改 2】：将图例放到左下角的空白处 (loc='lower left')，并加上半透明白色背景防遮挡
ax.legend(loc='lower left', frameon=True, facecolor='white', framealpha=0.85, fontsize=11, edgecolor='none')

ax.set_xlabel('Time relative to decision (s)', fontsize=12, labelpad=8)
ax.set_ylabel('Topological Emergence ΔA_inter(t)\n(Joint − sum of single brains)', fontsize=12, labelpad=8)
ax.set_title('Shared Topological Field Dynamics by Decision Outcome\n(All runs merged, 48 ROIs per brain)', fontsize=14, pad=12)
ax.grid(True, linestyle='-', alpha=0.25)

plt.tight_layout()
out_fig = os.path.join(OUT_DIR, "Fig6_dual_brain_shared_field.png")
plt.savefig(out_fig, dpi=300, bbox_inches='tight')
print(f"\n✅ 多run合并最终图已保存: {out_fig}")
plt.show()