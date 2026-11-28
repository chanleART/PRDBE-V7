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
DERIVED_DIR = os.path.join(DATA_DIR, "derived")
os.makedirs(DERIVED_DIR, exist_ok=True)
TR = 2.0
win_size = 15    # 30秒窗口
step_size = 2   # 4秒步长
win_before = 3  # 决策前12秒
win_after = 4   # 决策后16秒

# ========== 1. 扫描run并配对 ==========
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

valid_runs = {k: v for k, v in runs.items() 
              if v['A'] and v['B'] and v['events']}

# ========== 2. 加载图谱 ==========
atlas = datasets.fetch_atlas_harvard_oxford('cort-maxprob-thr25-2mm')
atlas_data_raw = np.squeeze(np.asarray(atlas.maps.dataobj))
atlas_3d_img = nib.Nifti1Image(atlas_data_raw.astype(np.float32), atlas.maps.affine)

# ========== 3. 工具函数 ==========
def resample_atlas_to_img(ref_path, atlas_img):
    ref_img = nib.load(ref_path)
    ref_3d = nib.Nifti1Image(ref_img.get_fdata()[..., 0], ref_img.affine)
    res = resample_from_to(atlas_img, ref_3d, order=0)
    return res.get_fdata().astype(int)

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
    means = np.mean(ts, axis=0)
    stds = np.std(ts, axis=0)
    stds[stds < 1e-6] = 1.0
    return (ts - means) / stds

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

def compute_mean_fc(win_A, win_B):
    """计算跨脑所有脑区对的平均绝对功能连接强度"""
    corr = np.corrcoef(win_A.T, win_B.T)
    cross_corr = corr[:win_A.shape[1], win_A.shape[1]:]
    return np.mean(np.abs(cross_corr))

# ========== 4. 遍历run，收集两类指标的epoch ==========
deltaA_coop, deltaA_mix, deltaA_defect = [], [], []
fc_coop, fc_mix, fc_defect = [], [], []
all_deltaA = []
all_fc = []

for run_id, files in valid_runs.items():
    boldA = os.path.join(data_dir, files['A'])
    boldB = os.path.join(data_dir, files['B'])
    evt_path = os.path.join(data_dir, files['events'])
    
    atlas_A = resample_atlas_to_img(boldA, atlas_3d_img)
    atlas_B = resample_atlas_to_img(boldB, atlas_3d_img)
    
    ts_A = extract_roi_ts(boldA, atlas_A)
    ts_B = extract_roi_ts(boldB, atlas_B)
    nt = min(ts_A.shape[0], ts_B.shape[0])
    ts_A, ts_B = ts_A[:nt], ts_B[:nt]
    ts_joint = np.hstack([ts_A, ts_B])
    
    n_wins = (nt - win_size) // step_size
    if n_wins <= 0: continue
    
    delta_A = np.zeros(n_wins)
    mean_fc = np.zeros(n_wins)
    t_axis = np.arange(n_wins) * step_size * TR + (win_size * TR / 2)
    
    for i in range(n_wins):
        s = i * step_size
        e = s + win_size
        wA = ts_A[s:e]
        wB = ts_B[s:e]
        wJ = ts_joint[s:e]
        
        aA = compute_beta1(wA)
        aB = compute_beta1(wB)
        aJ = compute_beta1(wJ)
        delta_A[i] = aJ - (aA + aB)
        mean_fc[i] = compute_mean_fc(wA, wB)
    
    all_deltaA.extend(delta_A)
    all_fc.extend(mean_fc)
    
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
    
    # 截取epoch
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
    
    deltaA_coop.extend(get_epochs(double_coop, delta_A, t_axis))
    deltaA_mix.extend(get_epochs(mixed, delta_A, t_axis))
    deltaA_defect.extend(get_epochs(double_defect, delta_A, t_axis))
    
    fc_coop.extend(get_epochs(double_coop, mean_fc, t_axis))
    fc_mix.extend(get_epochs(mixed, mean_fc, t_axis))
    fc_defect.extend(get_epochs(double_defect, mean_fc, t_axis))

# ========== 5. 叠加平均 ==========
n_lag = win_before + win_after + 1
lag_axis = (np.arange(n_lag) - win_before) * step_size * TR

def avg_segs(segs):
    if len(segs) < 2: return None, None, 0
    arr = np.array(segs)
    return np.mean(arr, 0), np.std(arr, 0)/np.sqrt(len(arr)), len(arr)

# ΔA 叠加
da_c_m, da_c_s, da_c_n = avg_segs(deltaA_coop)
da_m_m, da_m_s, da_m_n = avg_segs(deltaA_mix)
da_d_m, da_d_s, da_d_n = avg_segs(deltaA_defect)

# FC 叠加
fc_c_m, fc_c_s, fc_c_n = avg_segs(fc_coop)
fc_m_m, fc_m_s, fc_m_n = avg_segs(fc_mix)
fc_d_m, fc_d_s, fc_d_n = avg_segs(fc_defect)

# 全段相关性
corr_da_fc = np.corrcoef(all_deltaA, all_fc)[0, 1]

# ========== 6. 双栏对比图 ==========
plt.rcParams.update({
    'font.size': 12,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'grid.alpha': 0.2
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 6.5))

# 左图：ΔA 拓扑涌现
def plot_lines(ax, m_c, s_c, m_m, s_m, m_d, s_d, n_c, n_m, n_d, ylabel, title):
    if m_c is not None:
        ax.plot(lag_axis, m_c, color='#2ca02c', linewidth=2.5, label=f'Mutual coop (n={n_c})')
        ax.fill_between(lag_axis, m_c-s_c, m_c+s_c, color='#2ca02c', alpha=0.15)
    if m_m is not None:
        ax.plot(lag_axis, m_m, color='#d62728', linewidth=2.5, label=f'Unilateral def (n={n_m})')
        ax.fill_between(lag_axis, m_m-s_m, m_m+s_m, color='#d62728', alpha=0.15)
    if m_d is not None:
        ax.plot(lag_axis, m_d, color='#9467bd', linewidth=2.5, label=f'Mutual def (n={n_d})')
        ax.fill_between(lag_axis, m_d-s_d, m_d+s_d, color='#9467bd', alpha=0.15)
    
    ax.axvline(0, color='gray', linestyle='--', linewidth=1.2)
    ax.axhline(0, color='gray', linewidth=0.8)
    ax.set_xlabel('Time relative to decision (s)', fontsize=12, labelpad=8)
    ax.set_ylabel(ylabel, fontsize=12, labelpad=8)
    ax.set_title(title, fontsize=13, pad=10)
    ax.legend(loc='lower left', frameon=True, facecolor='white', framealpha=0.9, fontsize=10, edgecolor='none')
    ax.grid(True, linestyle='-', alpha=0.25)

plot_lines(ax1, 
           da_c_m, da_c_s, da_m_m, da_m_s, da_d_m, da_d_s, da_c_n, da_m_n, da_d_n,
           'Topological Emergence ΔA_inter(t)',
           'A. Shared Topological Field\n(β₁ emergence increment)')

plot_lines(ax2,
           fc_c_m, fc_c_s, fc_m_m, fc_m_s, fc_d_m, fc_d_s, fc_c_n, fc_m_n, fc_d_n,
           'Mean Cross-Brain FC strength',
           'B. Traditional Functional Connectivity\n(mean absolute correlation)')

plt.suptitle(f'ΔA_inter vs Traditional FC  |  Whole-sample correlation r = {corr_da_fc:.3f}',
             fontsize=14, y=1.02)
plt.tight_layout()

out_fig = os.path.join(OUT_DIR, "Fig8_deltaA_vs_FC.png")
plt.savefig(out_fig, dpi=300, bbox_inches='tight')
plt.close()

# 保存结果
np.savez(os.path.join(DERIVED_DIR, "v7_da_vs_fc.npz"),
         lag_axis=lag_axis,
         da_c_m=da_c_m, da_m_m=da_m_m, da_d_m=da_d_m,
         fc_c_m=fc_c_m, fc_m_m=fc_m_m, fc_d_m=fc_d_m,
         corr_da_fc=corr_da_fc)

print(f"\n===== 指标对比结果 =====")
print(f"ΔA 与 传统FC 全段相关系数: r = {corr_da_fc:.3f}")
print(f"ΔA 分层差(合作-双背叛): {da_c_m.mean() - da_d_m.mean():.3f}")
print(f"FC 分层差(合作-双背叛): {fc_c_m.mean() - fc_d_m.mean():.3f}")
print(f"\n✅ 对比图已保存: {out_fig}")
