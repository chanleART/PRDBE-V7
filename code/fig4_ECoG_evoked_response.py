import os
import numpy as np
import mne
import pandas as pd
import matplotlib.pyplot as plt

# ========== 路径配置 ==========
PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get("PRDBE_DATA_DIR", os.path.join(PACKAGE_ROOT, "data"))
OUT_DIR = os.environ.get("PRDBE_OUTPUT_DIR", os.path.join(PACKAGE_ROOT, "figures"))
os.makedirs(OUT_DIR, exist_ok=True)
data_dir = os.path.join(DATA_DIR, "ecog_prios")

# 脑电文件
clin_raw_path = os.path.join(data_dir, "clin_raw.fif")
prop_raw_path = os.path.join(data_dir, "prop_raw.fif")

# 事件文件
clin_events_tsv = os.path.join(data_dir,
    "sub-PRIOS01_ses-1_task-SPESclin_run-021358_events.tsv")
prop_events_tsv = os.path.join(data_dir,
    "sub-PRIOS01_ses-1_task-SPESprop_run-080807_events.tsv")

# ========== 辅助函数：读取事件并筛选脉冲刺激 ==========
def load_stim_events(tsv_path, sfreq):
    df = pd.read_csv(tsv_path, sep='\t')
    # 只保留电刺激事件，过滤伪迹
    mask = df['trial_type'] == 'electrical_stimulation'
    onsets = df.loc[mask, 'onset'].values
    samples = (onsets * sfreq).astype(int)
    events = np.column_stack([
        samples,
        np.zeros_like(samples),
        np.ones_like(samples)
    ])
    return events, onsets

# ========== 加载数据 ==========
print("加载数据中...")
# ✅ 修正：强制预加载数据，避免滤波报错
raw_clin = mne.io.read_raw_fif(clin_raw_path, preload=True, verbose=False)
raw_prop = mne.io.read_raw_fif(prop_raw_path, preload=True, verbose=False)
fs = raw_clin.info['sfreq']

events_clin, _ = load_stim_events(clin_events_tsv, fs)
events_prop, _ = load_stim_events(prop_events_tsv, fs)

print(f"清醒态有效刺激: {len(events_clin)} 次")
print(f"麻醉态有效刺激: {len(events_prop)} 次")

# ========== 截取脉冲响应片段 ==========
# 截取范围：刺激前 0.2s 基线 → 刺激后 1.0s 响应
tmin, tmax = -0.2, 1.0

# 低通滤波，去除高频噪声，聚焦慢响应成分
raw_clin_filt = raw_clin.copy().filter(l_freq=None, h_freq=30, verbose=False)
raw_prop_filt = raw_prop.copy().filter(l_freq=None, h_freq=30, verbose=False)

# 构造Epochs
epochs_clin = mne.Epochs(raw_clin_filt, events_clin,
                         tmin=tmin, tmax=tmax,
                         baseline=(-0.2, 0),
                         preload=True, verbose=False)
epochs_prop = mne.Epochs(raw_prop_filt, events_prop,
                         tmin=tmin, tmax=tmax,
                         baseline=(-0.2, 0),
                         preload=True, verbose=False)

# 叠加平均
evoked_clin = epochs_clin.average()
evoked_prop = epochs_prop.average()

# ========== 选取响应最强的通道绘制对比 ==========
# 取前10个通道平均看整体趋势
ch_idx = np.arange(10)
times = evoked_clin.times

resp_clin = np.mean(evoked_clin.data[ch_idx], axis=0)
resp_prop = np.mean(evoked_prop.data[ch_idx], axis=0)

plt.figure(figsize=(10, 5))
plt.plot(times, resp_clin, label='Awake (clin)', linewidth=2, color='#1f77b4')
plt.plot(times, resp_prop, label='Anesthetized (prop)', linewidth=2, color='#ff7f0e')
plt.axvline(0, color='gray', linestyle='--', label='Stimulus pulse')
plt.axhline(0, color='gray', linewidth=0.8)

plt.xlabel('Time relative to pulse (s)')
plt.ylabel('Mean ECoG response (μV)')
plt.title('Stimulus-Evoked Response: Awake vs Anesthetized')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

out_fig = os.path.join(OUT_DIR, "Fig4_ECoG_evoked_response.png")
plt.savefig(out_fig, dpi=300, bbox_inches='tight')
plt.close()

# 保存中间结果
evoked_clin.save(os.path.join(data_dir, "evoked_clin.fif"), overwrite=True)
evoked_prop.save(os.path.join(data_dir, "evoked_prop.fif"), overwrite=True)

print(f"\n✅ 脉冲响应对比图已生成: {out_fig}")
print("请观察：麻醉态的响应衰减是否比清醒态更快、振荡更少——这是记忆核衰减的直观表现")
