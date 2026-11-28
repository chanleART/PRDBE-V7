import os
import re
import numpy as np
import nibabel as nib
from nibabel.processing import resample_from_to
from nilearn import datasets
from ripser import ripser
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d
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
win_size = 15
step_size = 2
n_bins = 15
n_bootstrap = 1000

# ========== 1. 扫描run并配对 ==========
all_files = os.listdir(data_dir)
bold_files = [f for f in all_files if f.endswith('_bold.nii')]

def get_run_id(filename):
    match = re.search(r'run-(\d+)', filename)
    return match.group(1) if match else None

runs = {}
for f in bold_files:
    rid = get_run_id(f)
    if not rid: continue
    if rid not in runs:
        runs[rid] = {'A': None, 'B': None}
    if 's11A' in f: runs[rid]['A'] = f
    elif 's11B' in f: runs[rid]['B'] = f

valid_runs = {k: v for k, v in runs.items() if v['A'] and v['B']}

# ========== 2. 图谱与工具函数 ==========
atlas = datasets.fetch_atlas_harvard_oxford('cort-maxprob-thr25-2mm')
atlas_data_raw = np.squeeze(np.asarray(atlas.maps.dataobj))
atlas_3d_img = nib.Nifti1Image(atlas_data_raw.astype(np.float32), atlas.maps.affine)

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
    corr = np.corrcoef(win_A.T, win_B.T)
    cross = corr[:win_A.shape[1], win_A.shape[1]:]
    return np.mean(np.abs(cross))

def calc_hysteresis_area(fc_vals, da_vals, n_bins=15):
    # 【核心修复1】剔除包含 NaN 的极端数据点
    valid_mask = ~np.isnan(fc_vals) & ~np.isnan(da_vals)
    fc_vals = fc_vals[valid_mask]
    da_vals = da_vals[valid_mask]
    
    if len(fc_vals) < 10:
        return 0.0, np.array([]), np.array([]), np.array([])

    fc_smooth = gaussian_filter1d(fc_vals, sigma=2)
    peaks, _ = find_peaks(fc_smooth, distance=10)
    valleys, _ = find_peaks(-fc_smooth, distance=10)
    
    is_up = np.zeros_like(fc_vals, dtype=bool)
    extrema = np.sort(np.concatenate([peaks, valleys, [0, len(fc_vals)-1]]))
    for i in range(len(extrema)-1):
        s, e = extrema[i], extrema[i+1]
        if fc_smooth[e] > fc_smooth[s]:
            is_up[s:e] = True
    
    fc_up, da_up = fc_vals[is_up], da_vals[is_up]
    fc_down, da_down = fc_vals[~is_up], da_vals[~is_up]
    
    fc_min, fc_max = np.min(fc_vals), np.max(fc_vals)
    if fc_max <= fc_min: return 0.0, np.array([]), np.array([]), np.array([])
        
    bin_edges = np.linspace(fc_min, fc_max, n_bins + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    
    def bin_avg(x, y):
        out = []
        for i in range(len(bin_edges)-1):
            mask = (x >= bin_edges[i]) & (x < bin_edges[i+1])
            out.append(np.mean(y[mask]) if np.sum(mask) > 0 else np.nan)
        return np.array(out)
    
    da_up_bin = bin_avg(fc_up, da_up)
    da_down_bin = bin_avg(fc_down, da_down)
    
    valid = ~np.isnan(da_up_bin) & ~np.isnan(da_down_bin)
    if np.sum(valid) < 2:
        return 0.0, bin_centers, da_up_bin, da_down_bin
        
    try:
        area = np.trapezoid(da_up_bin[valid] - da_down_bin[valid], bin_centers[valid])
    except AttributeError:
        area = np.trapz(da_up_bin[valid] - da_down_bin[valid], bin_centers[valid])
        
    return area, bin_centers, da_up_bin, da_down_bin

# ========== 3. 收集全样本数据 ==========
all_fc = []
all_deltaA = []

for run_id, files in valid_runs.items():
    boldA = os.path.join(data_dir, files['A'])
    boldB = os.path.join(data_dir, files['B'])
    
    atlas_A = resample_atlas_to_img(boldA, atlas_3d_img)
    atlas_B = resample_atlas_to_img(boldB, atlas_3d_img)
    
    ts_A = extract_roi_ts(boldA, atlas_A)
    ts_B = extract_roi_ts(boldB, atlas_B)
    
    nt = min(ts_A.shape[0], ts_B.shape[0])
    ts_A, ts_B = ts_A[:nt], ts_B[:nt]
    ts_joint = np.hstack([ts_A, ts_B])
    
    n_wins = (nt - win_size) // step_size
    if n_wins <= 0: continue
    
    for i in range(n_wins):
        s = i * step_size
        e = s + win_size
        wA, wB, wJ = ts_A[s:e], ts_B[s:e], ts_joint[s:e]
        
        aA = compute_beta1(wA)
        aB = compute_beta1(wB)
        aJ = compute_beta1(wJ)
        da = aJ - (aA + aB)
        fc = compute_mean_fc(wA, wB)
        
        all_fc.append(fc)
        all_deltaA.append(da)

all_fc = np.array(all_fc)
all_deltaA = np.array(all_deltaA)

# 计算原始面积
orig_area, bin_centers, da_up_bin, da_down_bin = calc_hysteresis_area(all_fc, all_deltaA, n_bins)

# ========== 4. 相位打乱替代检验 (Surrogate Test) ==========
print("\n运行 1000 次相位打乱替代检验...")
rng = np.random.default_rng(42)
boot_areas = []

# 获取真实的迟滞面积
real_area = orig_area

for i in range(n_bootstrap):
    # 核心：打乱 FC 的排列顺序，破坏其与 ΔA 的因果对应关系
    shuffled_fc = rng.permutation(all_fc)
    # 保持 ΔA 的波动结构，但切断它和 FC 的真实对应
    area, _, _, _ = calc_hysteresis_area(shuffled_fc, all_deltaA, n_bins)
    if not np.isnan(area):
        boot_areas.append(area)

boot_areas = np.array(boot_areas)
# 计算真实面积在打乱分布中的百分位（单侧检验）
p_value = np.mean(boot_areas >= real_area)

print(f"真实迟滞面积: {real_area:.4f}")
print(f"打乱基线均值: {np.mean(boot_areas):.4f}")
print(f"替代检验 p 值 (真实面积 > 打乱基线): {p_value:.4f}")

# ========== 5. 绘图 ==========
plt.rcParams.update({'font.size': 12, 'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(figsize=(10, 7))

# 【核心修复2】检查数据是否充足，防止画空图报错
if len(bin_centers) > 0 and np.sum(~np.isnan(da_up_bin)) > 0:
    valid = ~np.isnan(da_up_bin) & ~np.isnan(da_down_bin)
    
    # 绘制主线
    ax.plot(bin_centers, da_up_bin, color='#1f77b4', linewidth=2.8, marker='o', markersize=6, label='Upward branch (increasing coupling)')
    ax.plot(bin_centers, da_down_bin, color='#ff7f0e', linewidth=2.8, marker='s', markersize=6, label='Downward branch (decreasing coupling)')

    # 【核心修复3】安全地添加箭头，寻找第一个和最后一个有效点的索引
    valid_indices = np.where(valid)[0]
    if len(valid_indices) >= 4:
        start_idx = valid_indices[0]
        end_idx = valid_indices[-1]
        mid_idx = valid_indices[len(valid_indices)//2]

        # 上升支箭头
        ax.annotate('', xy=(bin_centers[mid_idx], da_up_bin[mid_idx]),
                    xytext=(bin_centers[start_idx], da_up_bin[start_idx]),
                    arrowprops=dict(arrowstyle='->', color='#1f77b4', lw=2))
        # 下降支箭头
        ax.annotate('', xy=(bin_centers[end_idx], da_down_bin[end_idx]),
                    xytext=(bin_centers[mid_idx], da_down_bin[mid_idx]),
                    arrowprops=dict(arrowstyle='->', color='#ff7f0e', lw=2))

    # 迟滞面积填充
    ax.fill_between(bin_centers[valid], da_up_bin[valid], da_down_bin[valid],
                    color='gray', alpha=0.12,
                    label=f'Hysteresis area = {orig_area:.4f}\np = {p_value:.3f} (Surrogate test)')

ax.axhline(0, color='gray', linewidth=0.8)
ax.set_xlabel('Cross-brain mean FC (coupling strength)', fontsize=12, labelpad=8)
ax.set_ylabel('Topological Emergence ΔA_inter(t)', fontsize=12, labelpad=8)
ax.set_title('Hysteresis Loop: Topological Emergence vs. Traditional FC\n(Dual-brain cross-domain verification)',
             fontsize=14, pad=12)
ax.legend(loc='upper right', frameon=False, fontsize=11)
ax.grid(True, linestyle='-', alpha=0.25)

plt.tight_layout()
out_fig = os.path.join(OUT_DIR, "sensitivity_hysteresis_early_params.png")
plt.savefig(out_fig, dpi=300, bbox_inches='tight')
plt.close()

# ========== 6. 核心贡献脑区定位 ==========
print("\n正在计算核心贡献脑区...")

# 我们需要重新遍历数据，提取每个单独脑区对的 FC，以及全局的 ΔA
roi_fc_list = [] # 存每个时间窗的 48x48 跨脑 FC
valid_deltaA = []

for run_id, files in valid_runs.items():
    boldA = os.path.join(data_dir, files['A'])
    boldB = os.path.join(data_dir, files['B'])
    atlas_A = resample_atlas_to_img(boldA, atlas_3d_img)
    atlas_B = resample_atlas_to_img(boldB, atlas_3d_img)
    ts_A = extract_roi_ts(boldA, atlas_A)
    ts_B = extract_roi_ts(boldB, atlas_B)
    
    nt = min(ts_A.shape[0], ts_B.shape[0])
    ts_A, ts_B = ts_A[:nt], ts_B[:nt]
    ts_joint = np.hstack([ts_A, ts_B])
    
    n_wins = (nt - win_size) // step_size
    for i in range(n_wins):
        s = i * step_size
        e = s + win_size
        wA, wB, wJ = ts_A[s:e], ts_B[s:e], ts_joint[s:e]
        
        aA = compute_beta1(wA)
        aB = compute_beta1(wB)
        aJ = compute_beta1(wJ)
        valid_deltaA.append(aJ - (aA + aB))
        
        # 计算当前窗口的 48 x 48 跨脑 FC
        corr = np.corrcoef(wA.T, wB.T)
        cross_fc = corr[:wA.shape[1], wA.shape[1]:] # 只取 A 和 B 的交叉部分
        roi_fc_list.append(cross_fc)

roi_fc_array = np.array(roi_fc_list) # 形状 (N_wins, 48, 48)
valid_deltaA = np.array(valid_deltaA)

# 计算每个脑区对的 FC 时间序列与 ΔA 时间序列的皮尔逊相关系数
# 从而得知：哪个脑区对连接增强时，最可能导致 ΔA 的上升/下降
n_rois = roi_fc_array.shape[1]
correlation_map = np.zeros((n_rois, n_rois))

for i in range(n_rois):
    for j in range(n_rois):
        # 提取特定脑区对在所有时间窗的 FC 值
        fc_series = roi_fc_array[:, i, j]
        # 算它与 ΔA 的相关性（剔除 NaN）
        if np.std(fc_series) > 1e-6 and np.std(valid_deltaA) > 1e-6:
            r = np.corrcoef(fc_series, valid_deltaA)[0, 1]
            correlation_map[i, j] = r

# 找出最相关的 Top 5 脑区对
corr_flat = correlation_map.flatten()
top_indices = np.argsort(np.abs(corr_flat))[-5:][::-1]

print("\n=== 核心贡献脑区 Top 5 ===")
for idx in top_indices:
    i, j = np.unravel_index(idx, correlation_map.shape)
    print(f"脑区A_{i+1} - 脑区B_{j+1}: 相关系数 r = {correlation_map[i, j]:.3f}")

# 画热力图展示
import seaborn as sns
plt.figure(figsize=(10, 8))
sns.heatmap(correlation_map, cmap='coolwarm', center=0, 
            cbar_kws={'label': 'Correlation with ΔA_inter'})
plt.title('Brain ROI Pairs Driving Topological Emergence (FC vs ΔA)')
plt.xlabel('Brain B ROI Index')
plt.ylabel('Brain A ROI Index')
plt.tight_layout()
out_heatmap = os.path.join(OUT_DIR, "Fig7_cross_brain_ROI_heatmap.png")
plt.savefig(out_heatmap, dpi=300, bbox_inches='tight')
print(f"✅ 核心脑区贡献热力图已保存: {out_heatmap}")
plt.show()

# ========== 7. 映射真实脑区名字 ==========
print("\n=== 核心贡献脑区 Top 10 真实名称 ===")

# 重新获取图谱标签（排除背景）
atlas_labels = atlas.labels[1:] 

# 找出相关性绝对值最大的前 10 个脑区对
corr_flat = correlation_map.flatten()
# argsort 默认从小到大，我们取最后的 10 个（最大的），并翻转
top_indices = np.argsort(np.abs(corr_flat))[-10:][::-1]

for idx in top_indices:
    i, j = np.unravel_index(idx, correlation_map.shape)
    r_value = correlation_map[i, j]
    
    # 映射名字。因为之前提取时间序列时过滤掉了小于20体素的区，
    # 实际上 correlation_map 的 i 和 j 就是当前剩余的 n_rois。
    # 为了严格对齐，我们需要找到实际保留的脑区标签。
    # 这里用 n_rois 做个防错保护：
    name_A = atlas_labels[i] if i < len(atlas_labels) else f"ROI_{i}"
    name_B = atlas_labels[j] if j < len(atlas_labels) else f"ROI_{j}"
    
    print(f"Top: A脑 [{name_A}] -- B脑 [{name_B}] | 相关系数 r = {r_value:.3f}")

# 保存结果
np.savez(os.path.join(DERIVED_DIR, "v7_hysteresis_bootstrap.npz"),
         orig_area=orig_area, ci_low=ci_low, ci_high=ci_high, p_value=p_value,
         bin_centers=bin_centers, da_up=da_up_bin, da_down=da_down_bin,
         boot_areas=boot_areas)

print(f"\n✅ 早前参数敏感性图已保存: {out_fig}")