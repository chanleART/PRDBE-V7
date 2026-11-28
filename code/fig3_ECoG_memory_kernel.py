import os
import numpy as np
import mne
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt

# ========== 路径 ==========
PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get("PRDBE_DATA_DIR", os.path.join(PACKAGE_ROOT, "data"))
OUT_DIR = os.environ.get("PRDBE_OUTPUT_DIR", os.path.join(PACKAGE_ROOT, "figures"))
os.makedirs(OUT_DIR, exist_ok=True)
data_dir = os.path.join(DATA_DIR, "ecog_prios")
evoked_clin = mne.read_evokeds(os.path.join(data_dir, "evoked_clin.fif"))[0]
evoked_prop = mne.read_evokeds(os.path.join(data_dir, "evoked_prop.fif"))[0]
times = evoked_clin.times
fs = evoked_clin.info['sfreq']

# ========== 1. 选取响应显著的通道（取前20个通道平均） ==========
n_ch = 20
resp_clin = np.mean(evoked_clin.data[:n_ch], axis=0)
resp_prop = np.mean(evoked_prop.data[:n_ch], axis=0)

# ========== 2. 计算自相关函数，量化记忆衰减 ==========
def autocorr(x, max_lag):
    """计算归一化自相关函数"""
    x = x - np.mean(x)
    result = np.correlate(x, x, mode='full')
    result = result[len(result)//2:]
    result /= result[0]  # lag=0时归一化为1
    return result[:max_lag+1]

# 最大延迟 500ms
max_lag_ms = 500
max_lag = int(max_lag_ms / 1000 * fs)
lag_axis = np.arange(max_lag+1) / fs * 1000  # 单位：毫秒

acf_clin = autocorr(resp_clin, max_lag)
acf_prop = autocorr(resp_prop, max_lag)

# ========== 3. 指数拟合，提取记忆核时间常数 ==========
def exp_decay(t, tau, amp):
    return amp * np.exp(-t / tau)

# 从10ms开始拟合，避开0点跳变
fit_start = int(10 / 1000 * fs)
t_fit = lag_axis[fit_start:] / 1000  # 转秒

popt_clin, _ = curve_fit(exp_decay, t_fit, acf_clin[fit_start:],
                         p0=[0.1, 0.8], maxfev=5000)
popt_prop, _ = curve_fit(exp_decay, t_fit, acf_prop[fit_start:],
                         p0=[0.3, 0.8], maxfev=5000)

tau_clin = popt_clin[0] * 1000  # 转毫秒
tau_prop = popt_prop[0] * 1000

print(f"清醒态记忆核时间常数 τ = {tau_clin:.1f} ms")
print(f"麻醉态记忆核时间常数 τ = {tau_prop:.1f} ms")
print(f"麻醉后时间常数放大倍数: {tau_prop / tau_clin:.1f} 倍")

# ========== 4. 绘图 ==========
plt.rcParams.update({
    'font.size': 12,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'grid.alpha': 0.25
})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# 左图：自相关衰减曲线
ax1.plot(lag_axis, acf_clin, label=f'Awake  τ = {tau_clin:.0f} ms',
         color='#1f77b4', linewidth=2)
ax1.plot(lag_axis, acf_prop, label=f'Anesthetized  τ = {tau_prop:.0f} ms',
         color='#ff7f0e', linewidth=2)
# 拟合虚线
ax1.plot(lag_axis[fit_start:], exp_decay(t_fit, *popt_clin),
         color='#1f77b4', linestyle='--', linewidth=1.5)
ax1.plot(lag_axis[fit_start:], exp_decay(t_fit, *popt_prop),
         color='#ff7f0e', linestyle='--', linewidth=1.5)

ax1.set_xlabel('Time lag τ (ms)')
ax1.set_ylabel('Normalized autocorrelation')
ax1.set_title('Autocorrelation Decay (Memory Kernel)')
ax1.legend(frameon=False)
ax1.grid(True)

# 右图：原始响应对比
ax2.plot(times*1000, resp_clin, label='Awake', color='#1f77b4', linewidth=2)
ax2.plot(times*1000, resp_prop, label='Anesthetized', color='#ff7f0e', linewidth=2)
ax2.axvline(0, color='gray', linestyle='--')
ax2.axhline(0, color='gray', linewidth=0.8)
ax2.set_xlabel('Time relative to pulse (ms)')
ax2.set_ylabel('Mean ECoG response (μV)')
ax2.set_title('Stimulus-Evoked Response')
ax2.legend(frameon=False)
ax2.grid(True)

plt.tight_layout()
out_fig = os.path.join(OUT_DIR, "Fig3_ECoG_memory_kernel.png")
plt.savefig(out_fig, dpi=300, bbox_inches='tight')
plt.close()

print(f"\n✅ 记忆核对比图已保存: {out_fig}")
