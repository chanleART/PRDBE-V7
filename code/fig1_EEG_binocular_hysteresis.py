import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d

# ========== 路径配置 ==========
PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get("PRDBE_DATA_DIR", os.path.join(PACKAGE_ROOT, "data"))
OUT_DIR = os.environ.get("PRDBE_OUTPUT_DIR", os.path.join(PACKAGE_ROOT, "figures"))
os.makedirs(OUT_DIR, exist_ok=True)
data_dir = os.path.join(DATA_DIR, "eeg_binocular")
npz_path = os.path.join(data_dir, "all_trials_hysteresis_results.npz")
out_fig = os.path.join(OUT_DIR, "Fig1_EEG_binocular_hysteresis.png")

# ========== 加载数据 ==========
res = np.load(npz_path)
t = res['t_align']
avg_1 = res['avg_1']
avg_2 = res['avg_2']
cnt_1 = res['cnt_1']
cnt_2 = res['cnt_2']

# ========== 高斯平滑（保留趋势，滤除Alpha节律残差） ==========
# sigma 对应平滑强度，约 400ms 时间尺度
smooth_sigma = 8
avg1_s = gaussian_filter1d(avg_1, sigma=smooth_sigma)
avg2_s = gaussian_filter1d(avg_2, sigma=smooth_sigma)

# ========== 学术风格绘图 ==========
plt.rcParams.update({
    'font.size': 12,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'grid.alpha': 0.25
})

fig, ax = plt.subplots(figsize=(10, 5.5))

# 两条迟滞路径
ax.plot(t, avg1_s, color='#1f77b4', linewidth=2.2,
        label=f'Direction 1  (n = {cnt_1:,} events)')
ax.plot(t, avg2_s, color='#ff7f0e', linewidth=2.2,
        label=f'Direction 2  (n = {cnt_2:,} events)')

# 切换时刻标记
ax.axvline(0, color='#555555', linestyle='--', linewidth=1.2,
           label='Perceptual switch (t = 0)')

# 坐标轴与标题
ax.set_xlabel('Time relative to perceptual switch (s)', fontsize=13)
ax.set_ylabel('Mean Topological Strength A(t)\n(β₁ total lifetime, occipital α-band)', fontsize=13)
ax.set_title('Event-Aligned Topological Hysteresis in Binocular Rivalry',
             fontsize=14, pad=12)

ax.legend(frameon=False, loc='upper right')
ax.grid(True, linestyle='-')
ax.set_xlim(-3, 3)

plt.tight_layout()
plt.savefig(out_fig, dpi=300, bbox_inches='tight')
plt.close()

print(f"✅ 最终核心图已生成: {out_fig}")
print("   分辨率 300dpi，可直接用于论文/报告正文")
