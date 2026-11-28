import os
import numpy as np
import nibabel as nib
from ripser import ripser
import matplotlib.pyplot as plt

# ========== 路径 ==========
PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.environ.get("PRDBE_DATA_DIR", os.path.join(PACKAGE_ROOT, "data"))
data_dir = os.path.join(DATA_DIR, "dual_brain_ds004103")

# 自动扫描配对
all_files = os.listdir(data_dir)
bold_files = sorted([f for f in all_files if f.endswith('_bold.nii')])
brainA_files = sorted([f for f in bold_files if 's11A' in f])
brainB_files = sorted([f for f in bold_files if 's11B' in f])

brainA_path = os.path.join(data_dir, brainA_files[0])
brainB_path = os.path.join(data_dir, brainB_files[0])
print(f"使用数据:\n  A: {brainA_files[0]}\n  B: {brainB_files[0]}\n")

TR = 2.0
n_per_brain = 100  # 每个脑的采样节点数

# ========== 辅助函数 ==========
def sample_ts(img_path, n, seed=42):
    img = nib.load(img_path)
    data = img.get_fdata()
    data_2d = data.reshape(-1, data.shape[-1])
    mask = np.mean(data_2d, axis=1) > 0
    valid = np.where(mask)[0]
    np.random.seed(seed)
    idx = np.random.choice(valid, size=n, replace=False)
    ts = data_2d[idx].T
    ts = (ts - np.mean(ts, axis=0)) / (np.std(ts, axis=0) + 1e-8)
    return ts, data.shape[-1]

def cross_brain_beta1(win_ts_A, win_ts_B):
    """
    仅计算跨脑连接构成的二分网络的β₁总寿命
    win_ts_A: [n_A, win_len]
    win_ts_B: [n_B, win_len]
    """
    nA, w = win_ts_A.shape
    nB, w = win_ts_B.shape
    
    # 计算跨脑相关矩阵 [nA, nB]
    cross_corr = np.corrcoef(win_ts_A, win_ts_B)[:nA, nA:]
    
    # 构造完整的二分图距离矩阵：只保留跨脑边，脑内边全部置为无穷大（不参与拓扑）
    n_total = nA + nB
    dist = np.full((n_total, n_total), np.inf)
    np.fill_diagonal(dist, 0)
    
    # 填入跨脑距离
    cross_dist = 1 - np.abs(cross_corr)
    dist[:nA, nA:] = cross_dist
    dist[nA:, :nA] = cross_dist.T
    
    # ripser计算1维同调
    res = ripser(dist, distance_matrix=True, maxdim=1)
    h1 = res['dgms'][1]
    if len(h1) > 0:
        life = h1[:, 1] - h1[:, 0]
        life = life[np.isfinite(life)]
        return np.sum(life)
    return 0.0

# ========== 1. 提取时间序列 ==========
print("提取双脑时间序列...")
ts_A, nt_A = sample_ts(brainA_path, n_per_brain, 42)
ts_B, nt_B = sample_ts(brainB_path, n_per_brain, 123)

nt = min(nt_A, nt_B)
ts_A = ts_A[:nt]
ts_B = ts_B[:nt]
print(f"对齐后时间点: {nt}")

# ========== 2. 滑动窗口：仅跨脑拓扑 ==========
win_len = 5   # 窗口长度：5TR = 10秒，提高时间分辨率
step = 1      # 步长：1TR = 2秒
n_wins = (nt - win_len) // step

A_cross = np.zeros(n_wins)
t_axis = np.arange(n_wins) * step * TR + win_len*TR/2

print(f"\n计算跨脑共享拓扑，共 {n_wins} 个窗口...")
for i in range(n_wins):
    s = i * step
    e = s + win_len
    win_A = ts_A[s:e].T  # [n_per_brain, win_len]
    win_B = ts_B[s:e].T
    
    A_cross[i] = cross_brain_beta1(win_A, win_B)

# ========== 3. 随机基线：打乱B脑时间轴 ==========
print("计算随机基线...")
np.random.seed(999)
ts_B_shuf = ts_B[np.random.permutation(nt)]
A_rand = np.zeros(n_wins)

for i in range(n_wins):
    s = i * step
    e = s + win_len
    win_A = ts_A[s:e].T
    win_B = ts_B_shuf[s:e].T
    A_rand[i] = cross_brain_beta1(win_A, win_B)

# ========== 4. 统计与绘图 ==========
mean_real = np.mean(A_cross)
mean_rand = np.mean(A_rand)
std_real = np.std(A_cross)
std_rand = np.std(A_rand)

print("\n" + "="*50)
print("跨脑共享拓扑对比（仅二分网络）:")
print(f"  真实交互  均值={mean_real:.4f}  标准差={std_real:.4f}")
print(f"  随机基线  均值={mean_rand:.4f}  标准差={std_rand:.4f}")
if mean_rand > 0:
    print(f"  真实交互增强: {(mean_real/mean_rand - 1)*100:.1f}%")

plt.rcParams.update({
    'font.size': 12,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'grid.alpha': 0.25
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# 左图：时序
ax1.plot(t_axis, A_cross, label='Real interaction',
         color='#1f77b4', linewidth=1.1, alpha=0.9)
ax1.plot(t_axis, A_rand, label='Shuffled baseline',
         color='#999', linewidth=1.1, alpha=0.7, linestyle='--')
ax1.set_xlabel('Time (s)')
ax1.set_ylabel('Cross-Brain Topological Strength\n(β₁ of bipartite inter-brain network)')
ax1.set_title('Dynamics of Intersubjective Shared Topological Field')
ax1.legend(frameon=False)
ax1.grid(True)

# 右图：分布
bp = ax2.boxplot([A_cross, A_rand], patch_artist=True, widths=0.5)
colors = ['#1f77b4', '#cccccc']
for patch, c in zip(bp['boxes'], colors):
    patch.set_facecolor(c)
    patch.set_alpha(0.6)
ax2.set_xticklabels(['Real interaction', 'Shuffled baseline'])
ax2.set_ylabel('Cross-Brain A_inter(t)')
ax2.set_title('Distribution Comparison')
ax2.grid(True, axis='y')

plt.suptitle('Cross-Brain Shared Topological Field (Bipartite Network Only)',
             fontsize=14, y=1.02)
plt.tight_layout()

out_fig = os.path.join(data_dir, "cross_brain_topology_comparison.png")
plt.savefig(out_fig, dpi=300, bbox_inches='tight')
plt.close()

# 保存结果
np.savez(os.path.join(data_dir, "cross_brain_results.npz"),
         A_cross=A_cross, A_rand=A_rand, t_axis=t_axis)

print(f"\n✅ 结果图已保存: {out_fig}")
print("核心判据：真实交互的跨脑β₁显著高于随机基线，即为共享拓扑场涌现的直接证据")
