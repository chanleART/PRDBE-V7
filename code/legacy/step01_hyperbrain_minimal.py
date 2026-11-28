import os
import glob
import numpy as np
import nibabel as nib
from ripser import ripser
import matplotlib.pyplot as plt

# ========== 只需要改这一行文件夹路径 ==========
PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.environ.get("PRDBE_DATA_DIR", os.path.join(PACKAGE_ROOT, "data"))
data_dir = os.path.join(DATA_DIR, "dual_brain_ds004103")

# ========== 自动扫描并配对双脑文件 ==========
all_bold = sorted(glob.glob(os.path.join(data_dir, "sub-s11*_task-OTCG_*_bold.nii")))
brainA_files = [f for f in all_bold if "s11A" in f]
brainB_files = [f for f in all_bold if "s11B" in f]

if len(brainA_files) == 0 or len(brainB_files) == 0:
    print("❌ 未找到配对的双脑bold文件，请检查文件夹路径")
    print("当前找到的文件：")
    for f in all_bold:
        print(f"  - {os.path.basename(f)}")
    exit()

# 取第一个配对的run
brainA_path = brainA_files[0]
brainB_path = brainB_files[0]
print(f"自动配对：")
print(f"  脑A: {os.path.basename(brainA_path)}")
print(f"  脑B: {os.path.basename(brainB_path)}")

TR = 2.0
n_sample_per_brain = 100  # 内存不够可降到50

# ========== 辅助函数 ==========
def sample_voxel_ts(img_path, n_samples, seed=42):
    img = nib.load(img_path)
    data = img.get_fdata()
    data_2d = data.reshape(-1, data.shape[-1])
    
    mask = np.mean(data_2d, axis=1) > 0
    valid = np.where(mask)[0]
    
    np.random.seed(seed)
    idx = np.random.choice(valid, size=n_samples, replace=False)
    ts = data_2d[idx].T
    
    ts = (ts - np.mean(ts, axis=0)) / (np.std(ts, axis=0) + 1e-8)
    return ts, data.shape[-1]

# ========== 1. 提取并拼接超脑矩阵 ==========
print("\n提取脑A时间序列...")
ts_A, nt_A = sample_voxel_ts(brainA_path, n_sample_per_brain, seed=42)
print("提取脑B时间序列...")
ts_B, nt_B = sample_voxel_ts(brainB_path, n_sample_per_brain, seed=123)

nt = min(nt_A, nt_B)
ts_A = ts_A[:nt]
ts_B = ts_B[:nt]
ts_hyper = np.column_stack([ts_A, ts_B])
print(f"超脑矩阵：时间点={nt}, 节点数={ts_hyper.shape[1]}")

# ========== 2. 滑动窗口计算共享拓扑强度 ==========
win_len = 10
step = 2
n_wins = (nt - win_len) // step
A_inter = np.zeros(n_wins)
t_axis = np.arange(n_wins) * step * TR + (win_len * TR) / 2

print(f"\n计算真实交互拓扑，共 {n_wins} 个窗口...")
for i in range(n_wins):
    start = i * step
    end = start + win_len
    win_ts = ts_hyper[start:end].T
    
    corr = np.corrcoef(win_ts)
    dist = 1 - np.abs(corr)
    np.fill_diagonal(dist, 0)
    
    res = ripser(dist, distance_matrix=True, maxdim=1)
    h1 = res['dgms'][1]
    if len(h1) > 0:
        life = h1[:, 1] - h1[:, 0]
        life = life[np.isfinite(life)]
        A_inter[i] = np.sum(life)

# ========== 3. 随机基线对照 ==========
print("计算随机基线...")
np.random.seed(999)
ts_B_shuf = ts_B[np.random.permutation(nt)]
ts_hyper_rand = np.column_stack([ts_A, ts_B_shuf])

A_rand = np.zeros(n_wins)
for i in range(n_wins):
    start = i * step
    end = start + win_len
    win_ts = ts_hyper_rand[start:end].T
    corr = np.corrcoef(win_ts)
    dist = 1 - np.abs(corr)
    np.fill_diagonal(dist, 0)
    res = ripser(dist, distance_matrix=True, maxdim=1)
    h1 = res['dgms'][1]
    if len(h1) > 0:
        life = h1[:, 1] - h1[:, 0]
        life = life[np.isfinite(life)]
        A_rand[i] = np.sum(life)

# ========== 4. 绘图 ==========
plt.rcParams.update({
    'font.size': 12,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'grid.alpha': 0.25
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

ax1.plot(t_axis, A_inter, label='Real interaction',
         color='#1f77b4', linewidth=1.2, alpha=0.9)
ax1.plot(t_axis, A_rand, label='Shuffled baseline',
         color='#999999', linewidth=1.2, alpha=0.7, linestyle='--')
ax1.set_xlabel('Time (s)')
ax1.set_ylabel('Intersubjective Topological Strength A_inter(t)\n(β₁ total lifetime, hyper-brain)')
ax1.set_title('Shared Topological Field: Real vs Shuffled')
ax1.legend(frameon=False)
ax1.grid(True)

data = [A_inter, A_rand]
labels_bar = ['Real interaction', 'Shuffled baseline']
bp = ax2.boxplot(data, patch_artist=True, widths=0.5)
colors = ['#1f77b4', '#cccccc']
for patch, c in zip(bp['boxes'], colors):
    patch.set_facecolor(c)
    patch.set_alpha(0.6)
ax2.set_xticklabels(labels_bar)
ax2.set_ylabel('A_inter(t)')
ax2.set_title('Distribution Comparison')
ax2.grid(True, axis='y')

plt.suptitle('Dual-Brain Intersubjective Shared Topological Field',
             fontsize=14, y=1.02)
plt.tight_layout()

out_fig = os.path.join(data_dir, "hyperbrain_baseline_comparison.png")
plt.savefig(out_fig, dpi=300, bbox_inches='tight')
plt.close()

# 核心统计
mean_real = np.mean(A_inter)
mean_rand = np.mean(A_rand)
print("\n" + "="*50)
print("基线对比结果:")
print(f"  真实交互  均值={mean_real:.4f}  标准差={np.std(A_inter):.4f}")
print(f"  随机基线  均值={mean_rand:.4f}  标准差={np.std(A_rand):.4f}")
if mean_rand > 0:
    print(f"  真实交互拓扑增强: {(mean_real/mean_rand - 1)*100:.1f}%")

print(f"\n✅ 结果图已保存: {out_fig}")
