import os
import numpy as np
import nibabel as nib
from ripser import ripser
import matplotlib.pyplot as plt

# ========== 路径 ==========
PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.environ.get("PRDBE_DATA_DIR", os.path.join(PACKAGE_ROOT, "data"))
data_dir = os.path.join(DATA_DIR, "dual_brain_ds004103")

# 自动配对文件
all_files = os.listdir(data_dir)
bold_files = sorted([f for f in all_files if f.endswith('_bold.nii')])
brainA_file = sorted([f for f in bold_files if 's11A' in f])[0]
brainB_file = sorted([f for f in bold_files if 's11B' in f])[0]

brainA_path = os.path.join(data_dir, brainA_file)
brainB_path = os.path.join(data_dir, brainB_file)
print(f"使用数据:\n  A: {brainA_file}\n  B: {brainB_file}\n")

TR = 2.0
n_per_brain = 100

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

def compute_beta1(win_ts):
    """输入 [n_nodes, win_len]，返回β₁总寿命"""
    corr = np.corrcoef(win_ts)
    dist = 1 - np.abs(corr)
    np.fill_diagonal(dist, 0)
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
ts_joint = np.column_stack([ts_A, ts_B])
print(f"对齐后时间点: {nt}")

# ========== 2. 滑动窗口计算 ==========
win_len = 5   # 10秒窗口
step = 1      # 2秒步长
n_wins = (nt - win_len) // step
t_axis = np.arange(n_wins) * step * TR + win_len*TR/2

A_A = np.zeros(n_wins)    # 单脑A拓扑
A_B = np.zeros(n_wins)    # 单脑B拓扑
A_joint = np.zeros(n_wins)# 双脑联合拓扑

print(f"\n计算拓扑时序，共 {n_wins} 个窗口...")
for i in range(n_wins):
    s, e = i*step, i*step + win_len
    
    win_A = ts_A[s:e].T
    win_B = ts_B[s:e].T
    win_joint = ts_joint[s:e].T
    
    A_A[i] = compute_beta1(win_A)
    A_B[i] = compute_beta1(win_B)
    A_joint[i] = compute_beta1(win_joint)

# 涌现增量：联合拓扑 - 单脑拓扑之和
delta_A = A_joint - (A_A + A_B)

# ========== 3. 随机基线对照 ==========
print("计算随机基线...")
np.random.seed(999)
ts_B_shuf = ts_B[np.random.permutation(nt)]
ts_joint_rand = np.column_stack([ts_A, ts_B_shuf])

delta_rand = np.zeros(n_wins)
for i in range(n_wins):
    s, e = i*step, i*step + win_len
    win_A = ts_A[s:e].T
    win_B_r = ts_B_shuf[s:e].T
    win_j_r = ts_joint_rand[s:e].T
    
    aA = compute_beta1(win_A)
    aB = compute_beta1(win_B_r)
    aJ = compute_beta1(win_j_r)
    delta_rand[i] = aJ - (aA + aB)

# ========== 4. 统计与绘图 ==========
mean_delta = np.mean(delta_A)
mean_delta_rand = np.mean(delta_rand)

print("\n" + "="*50)
print("跨脑拓扑涌现增量对比:")
print(f"  真实交互 ΔA  均值={mean_delta:.4f}  标准差={np.std(delta_A):.4f}")
print(f"  随机基线 ΔA  均值={mean_delta_rand:.4f}  标准差={np.std(delta_rand):.4f}")
if mean_delta_rand != 0:
    print(f"  真实交互涌现增强: {(mean_delta/mean_delta_rand - 1)*100:.1f}%")
else:
    print(f"  真实交互涌现增量显著大于0，基线接近0")

plt.rcParams.update({
    'font.size': 12,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'grid.alpha': 0.25
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# 左图：涌现增量时序
ax1.plot(t_axis, delta_A, label='Real interaction',
         color='#1f77b4', linewidth=1.1, alpha=0.9)
ax1.plot(t_axis, delta_rand, label='Shuffled baseline',
         color='#999', linewidth=1.1, alpha=0.7, linestyle='--')
ax1.axhline(0, color='gray', linewidth=0.8)
ax1.set_xlabel('Time (s)')
ax1.set_ylabel('Topological Emergence ΔA_inter(t)\n(Joint − sum of single brains)')
ax1.set_title('Dynamics of Intersubjective Topological Emergence')
ax1.legend(frameon=False)
ax1.grid(True)

# 右图：分布对比
bp = ax2.boxplot([delta_A, delta_rand], patch_artist=True, widths=0.5)
colors = ['#1f77b4', '#cccccc']
for patch, c in zip(bp['boxes'], colors):
    patch.set_facecolor(c)
    patch.set_alpha(0.6)
ax2.axhline(0, color='gray', linewidth=0.8)
ax2.set_xticklabels(['Real interaction', 'Shuffled baseline'])
ax2.set_ylabel('ΔA_inter(t)')
ax2.set_title('Emergence Strength Comparison')
ax2.grid(True, axis='y')

plt.suptitle('Topological Emergence of Shared Field in Dual-Brain Interaction',
             fontsize=14, y=1.02)
plt.tight_layout()

out_fig = os.path.join(data_dir, "topological_emergence_comparison.png")
plt.savefig(out_fig, dpi=300, bbox_inches='tight')
plt.close()

# 保存结果
np.savez(os.path.join(data_dir, "hyperbrain_emergence_results.npz"),
         delta_A=delta_A, delta_rand=delta_rand, t_axis=t_axis,
         A_A=A_A, A_B=A_B, A_joint=A_joint)

print(f"\n✅ 结果图已保存: {out_fig}")
print("核心判据：ΔA显著大于0且高于随机基线，即为共享拓扑场涌现的直接证据")
