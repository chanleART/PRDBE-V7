import os
import numpy as np
import nibabel as nib
from ripser import ripser
import matplotlib.pyplot as plt

# ========== 路径（已简化，无空格无括号） ==========
PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.environ.get("PRDBE_DATA_DIR", os.path.join(PACKAGE_ROOT, "data"))
data_dir = os.path.join(DATA_DIR, "dual_brain_ds004103")

# ========== 自动扫描配对 ==========
all_files = os.listdir(data_dir)
bold_files = sorted([f for f in all_files if f.endswith('_bold.nii')])

print(f"找到 {len(bold_files)} 个bold文件:")
for f in bold_files:
    print(f"  - {f}")

brainA = sorted([f for f in bold_files if 's11A' in f])
brainB = sorted([f for f in bold_files if 's11B' in f])

if len(brainA) == 0 or len(brainB) == 0:
    print("\n❌ 未找到A/B配对文件")
    exit()

brainA_path = os.path.join(data_dir, brainA[0])
brainB_path = os.path.join(data_dir, brainB[0])
print(f"\n配对第一组:")
print(f"  A: {brainA[0]}")
print(f"  B: {brainB[0]}")

TR = 2.0
n_sample = 100  # 每个脑采样体素数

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

# ========== 1. 提取+拼接超脑 ==========
print("\n提取时间序列...")
ts_A, nt_A = sample_ts(brainA_path, n_sample, 42)
ts_B, nt_B = sample_ts(brainB_path, n_sample, 123)

nt = min(nt_A, nt_B)
ts_hyper = np.column_stack([ts_A[:nt], ts_B[:nt]])
print(f"超脑矩阵: {nt} 时间点 × {ts_hyper.shape[1]} 节点")

# ========== 2. 滑动窗口拓扑计算 ==========
win_len, step = 10, 2
n_wins = (nt - win_len) // step
A_inter = np.zeros(n_wins)
t_axis = np.arange(n_wins) * step * TR + win_len*TR/2

print(f"\n计算真实交互拓扑 ({n_wins} 窗口)...")
for i in range(n_wins):
    s, e = i*step, i*step + win_len
    corr = np.corrcoef(ts_hyper[s:e].T)
    dist = 1 - np.abs(corr)
    np.fill_diagonal(dist, 0)
    res = ripser(dist, distance_matrix=True, maxdim=1)
    h1 = res['dgms'][1]
    if len(h1) > 0:
        life = h1[:,1] - h1[:,0]
        life = life[np.isfinite(life)]
        A_inter[i] = np.sum(life)

# ========== 3. 随机基线 ==========
print("计算随机基线...")
np.random.seed(999)
ts_B_shuf = ts_B[:nt][np.random.permutation(nt)]
ts_rand = np.column_stack([ts_A[:nt], ts_B_shuf])
A_rand = np.zeros(n_wins)

for i in range(n_wins):
    s, e = i*step, i*step + win_len
    corr = np.corrcoef(ts_rand[s:e].T)
    dist = 1 - np.abs(corr)
    np.fill_diagonal(dist, 0)
    res = ripser(dist, distance_matrix=True, maxdim=1)
    h1 = res['dgms'][1]
    if len(h1) > 0:
        life = h1[:,1] - h1[:,0]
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
         color='#1f77b4', linewidth=1.2)
ax1.plot(t_axis, A_rand, label='Shuffled baseline',
         color='#999', linewidth=1.2, linestyle='--')
ax1.set_xlabel('Time (s)')
ax1.set_ylabel('Intersubjective Topological Strength A_inter(t)')
ax1.set_title('Shared Topological Field Dynamics')
ax1.legend(frameon=False)
ax1.grid(True)

bp = ax2.boxplot([A_inter, A_rand], patch_artist=True, widths=0.5)
colors = ['#1f77b4', '#ccc']
for patch, c in zip(bp['boxes'], colors):
    patch.set_facecolor(c)
    patch.set_alpha(0.6)
ax2.set_xticklabels(['Real interaction', 'Shuffled baseline'])
ax2.set_ylabel('A_inter(t)')
ax2.set_title('Distribution Comparison')
ax2.grid(True, axis='y')

plt.suptitle('Dual-Brain Intersubjective Shared Topological Field',
             fontsize=14, y=1.02)
plt.tight_layout()

out_fig = os.path.join(data_dir, "hyperbrain_baseline.png")
plt.savefig(out_fig, dpi=300, bbox_inches='tight')
plt.close()

# 统计
m_real, m_rand = np.mean(A_inter), np.mean(A_rand)
print("\n" + "="*50)
print(f"真实交互 均值={m_real:.4f}  标准差={np.std(A_inter):.4f}")
print(f"随机基线 均值={m_rand:.4f}  标准差={np.std(A_rand):.4f}")
if m_rand > 0:
    print(f"拓扑增强幅度: {(m_real/m_rand - 1)*100:.1f}%")

print(f"\n✅ 结果图已保存: {out_fig}")
