import os
import numpy as np
import csv
import matplotlib.pyplot as plt

# ========== 路径 ==========
PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.environ.get("PRDBE_DATA_DIR", os.path.join(PACKAGE_ROOT, "data"))
data_dir = os.path.join(DATA_DIR, "dual_brain_ds004103")

# 加载拓扑时序
res = np.load(os.path.join(data_dir, "final_hyperbrain_results.npz"))
delta_A = res['delta_A']
t_axis = res['t_axis']

# 读取事件
events_file = sorted([f for f in os.listdir(data_dir) if 's11A' in f and f.endswith('_events.tsv')])[0]
fpath = os.path.join(data_dir, events_file)

# ========== 解析事件 ==========
cond_high = []   # 200条件：高奖励情境
cond_low = []    # 150条件：低奖励情境
dec_times_high = []
dec_times_low = []

with open(fpath, 'r') as f:
    reader = csv.DictReader(f, delimiter='\t')
    for row in reader:
        try:
            cond = row['Cond_1_200_2_150_HasBeenChangedTo200_150'].strip()
            dec_time = float(row['DecEndS1'])  # 决策结束时刻
            
            if cond == '200':
                cond_high.append(row)
                dec_times_high.append(dec_time)
            elif cond == '150':
                cond_low.append(row)
                dec_times_low.append(dec_time)
        except:
            pass

print(f"高奖励(200)试次: {len(dec_times_high)} 次")
print(f"低奖励(150)试次: {len(dec_times_low)} 次")

# ========== 事件对齐叠加 ==========
win_before = 5  # 决策前10秒
win_after = 5   # 决策后10秒
n_lag = win_before + win_after + 1
lag_axis = (np.arange(n_lag) - win_before) * 2  # 单位：秒

def epoch_average(event_times, signal, t_axis, win_before, win_after):
    epochs = []
    for et in event_times:
        idx = np.argmin(np.abs(t_axis - et))
        s = idx - win_before
        e = idx + win_after + 1
        if s >= 0 and e <= len(signal):
            epochs.append(signal[s:e])
    if len(epochs) == 0:
        return None, None
    epochs = np.array(epochs)
    mean = np.mean(epochs, axis=0)
    sem = np.std(epochs, axis=0) / np.sqrt(len(epochs))
    return mean, sem

mean_high, sem_high = epoch_average(dec_times_high, delta_A, t_axis, win_before, win_after)
mean_low, sem_low = epoch_average(dec_times_low, delta_A, t_axis, win_before, win_after)

# ========== 空值保护 + 绘图 ==========
plt.rcParams.update({
    'font.size': 12,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'grid.alpha': 0.25
})

fig, ax = plt.subplots(figsize=(10, 5.5))

if mean_high is not None:
    ax.plot(lag_axis, mean_high, color='#1f77b4', linewidth=2.2, label='High reward (200)')
    ax.fill_between(lag_axis, mean_high-sem_high, mean_high+sem_high,
                    color='#1f77b4', alpha=0.15)

if mean_low is not None:
    ax.plot(lag_axis, mean_low, color='#ff7f0e', linewidth=2.2, label='Low reward (150)')
    ax.fill_between(lag_axis, mean_low-sem_low, mean_low+sem_low,
                    color='#ff7f0e', alpha=0.15)

ax.axvline(0, color='gray', linestyle='--', linewidth=1, label='Decision end')
ax.axhline(0, color='gray', linewidth=0.8)

ax.set_xlabel('Time relative to decision (s)')
ax.set_ylabel('Topological Emergence ΔA_inter(t)')
ax.set_title('Event-Related Shared Topological Field:\nHigh vs Low Reward Condition')
ax.legend(frameon=False)
ax.grid(True, linestyle='-')

plt.tight_layout()
out_fig = os.path.join(data_dir, "event_related_topological_conditions.png")
plt.savefig(out_fig, dpi=300, bbox_inches='tight')
plt.close()

print(f"\n✅ 条件对比图已保存: {out_fig}")
print("核心观察：决策时刻是否出现拓扑跃迁，高/低奖励条件是否存在强度差异")
