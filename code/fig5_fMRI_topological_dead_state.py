import os
import numpy as np
import matplotlib.pyplot as plt

# ========== 加载结果 ==========
PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get("PRDBE_DATA_DIR", os.path.join(PACKAGE_ROOT, "data"))
OUT_DIR = os.environ.get("PRDBE_OUTPUT_DIR", os.path.join(PACKAGE_ROOT, "figures"))
os.makedirs(OUT_DIR, exist_ok=True)
data_dir = os.path.join(DATA_DIR, "fmri_michigan")
res = np.load(os.path.join(data_dir, "fmri_topology_fast_results.npz"))
awake_A, awake_t = res['awake_A'], res['awake_t']
anes_A, anes_t = res['anes_A'], res['anes_t']

mean_awake, std_awake = np.mean(awake_A), np.std(awake_A)
mean_anes, std_anes = np.mean(anes_A), np.std(anes_A)

# ========== 全局风格 ==========
plt.rcParams.update({
    'font.size': 12,
    'font.family': 'Arial',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'grid.alpha': 0.2,
    'figure.dpi': 150
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

# ===== 左图：时序对比 =====
t_cut = 200
mask_a = awake_t <= t_cut
mask_b = anes_t <= t_cut

ax1.plot(awake_t[mask_a], awake_A[mask_a],
         color='#1f77b4', linewidth=1.1, alpha=0.9, label='Awake (rest)')
ax1.plot(anes_t[mask_b], anes_A[mask_b],
         color='#d62728', linewidth=1.8, label='Anesthetized')

ax1.set_xlabel('Time (s)', fontsize=12)
ax1.set_ylabel('Topological Strength A(t)\n(β₁ total lifetime)', fontsize=12)
ax1.set_title('Dynamic Topological Fluctuation', fontsize=13, pad=10)
ax1.legend(frameon=False, loc='upper right')
ax1.grid(True, linestyle='-')
ax1.set_ylim(bottom=-1)

# ===== 右图：均值对比 =====
x = [0, 1]
heights = [mean_awake, mean_anes]
errors = [std_awake, std_anes]
colors = ['#1f77b4', '#d62728']

bars = ax2.bar(x, heights, yerr=errors, capsize=8,
               color=colors, alpha=0.75, width=0.55,
               edgecolor='white', linewidth=1.5)

ax2.set_xticks(x)
ax2.set_xticklabels(['Awake', 'Anesthetized'], fontsize=12)
ax2.set_ylabel('Mean Topological Strength A(t)', fontsize=12)
ax2.set_title('Group Level Comparison', fontsize=13, pad=10)
ax2.grid(True, axis='y', linestyle='-')

# 数值标注（避开重叠）
ax2.text(0, mean_awake + std_awake + 0.8,
         f'{mean_awake:.2f}\n± {std_awake:.2f}',
         ha='center', va='bottom', fontsize=11)
ax2.text(1, mean_anes + 0.8,
         f'{mean_anes:.2f}\n± {std_anes:.2f}',
         ha='center', va='bottom', fontsize=11)

# 总标题（调整位置，避免重叠）
plt.suptitle('Whole-Brain Topological Collapse Under Propofol Anesthesia',
             fontsize=14, y=1.03, fontweight='normal')

plt.tight_layout()
out_path = os.path.join(OUT_DIR, "Fig5_fMRI_topological_dead_state.png")
plt.savefig(out_path, dpi=300, bbox_inches='tight')
plt.close()

print(f"✅ 润色后fMRI最终图已保存: {out_path}")
print(f"   修复了文字重叠，统一了学术配色与版式")
