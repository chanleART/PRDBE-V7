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

# ========== 分类 ==========
double_coop = []
mixed = []
double_defect = []

with open(fpath, 'r') as f:
    reader = csv.DictReader(f, delimiter='\t')
    for row in reader:
        try:
            dec_time = float(row['DecEndS1'])
            rwA = float(row['rwPA_rewardToPa_'])
            rwB = float(row['rwPB'])
            if rwA > 0 and rwB > 0:
                double_coop.append(dec_time)
            elif (rwA == 0 and rwB > 0) or (rwA > 0 and rwB == 0):
                mixed.append(dec_time)
            elif rwA == 0 and rwB == 0:
                double_defect.append(dec_time)
        except:
            pass

# ========== 叠加 ==========
win_before, win_after = 5, 5
n_lag = win_before + win_after + 1
lag_axis = (np.arange(n_lag) - win_before) * 2

def epoch_avg(events, sig, taxis, wb, wa):
    eps = []
    for et in events:
        idx = np.argmin(np.abs(taxis - et))
        s, e = idx-wb, idx+wa+1
        if 0 <= s and e <= len(sig):
            eps.append(sig[s:e])
    if len(eps) < 2:
        return None, None, len(eps)
    eps = np.array(eps)
    return np.mean(eps,0), np.std(eps,0)/np.sqrt(len(eps)), len(eps)

m_coop, s_coop, n_c = epoch_avg(double_coop, delta_A, t_axis, win_before, win_after)
m_mix, s_mix, n_m = epoch_avg(mixed, delta_A, t_axis, win_before, win_after)
m_def, s_def, n_d = epoch_avg(double_defect, delta_A, t_axis, win_before, win_after)

# ========== 绘图 ==========
plt.rcParams.update({
    'font.size': 12,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'grid.alpha': 0.2,
    'legend.frameon': False
})

fig, ax = plt.subplots(figsize=(11, 6.2))

# 绘制三条曲线
if m_coop is not None:
    ax.plot(lag_axis, m_coop, color='#2ca02c', linewidth=2.5,
            label=f'Mutual cooperation (n={n_c})')
    ax.fill_between(lag_axis, m_coop-s_coop, m_coop+s_coop,
                    color='#2ca02c', alpha=0.12)

if m_mix is not None:
    ax.plot(lag_axis, m_mix, color='#d62728', linewidth=2.5,
            label=f'Unilateral defection (n={n_m})')
    ax.fill_between(lag_axis, m_mix-s_mix, m_mix+s_mix,
                    color='#d62728', alpha=0.12)

if m_def is not None:
    ax.plot(lag_axis, m_def, color='#9467bd', linewidth=2.5,
            label=f'Mutual defection (n={n_d})')
    ax.fill_between(lag_axis, m_def-s_def, m_def+s_def,
                    color='#9467bd', alpha=0.12)

# 参考线
ax.axvline(0, color='gray', linestyle='--', linewidth=1.2)
ax.text(0.2, -0.12, 'Decision moment', color='gray', fontsize=10, va='top')
ax.axhline(0, color='gray', linewidth=0.8)

# 坐标轴与标题
ax.set_xlabel('Time relative to decision (s)', fontsize=12, labelpad=8)
ax.set_ylabel('Topological Emergence ΔA_inter(t)\n(Joint − sum of single brains)', fontsize=12, labelpad=8)
ax.set_title('Shared Topological Field Dynamics by Decision Outcome', fontsize=14, pad=12)

# 图例放右上角，不挡曲线
ax.legend(loc='upper right', bbox_to_anchor=(1, 0.98), fontsize=11)
ax.grid(True, linestyle='-', alpha=0.25)
ax.set_xlim(-10.5, 10.5)

plt.tight_layout()
out_fig = os.path.join(data_dir, "decision_outcome_clean.png")
plt.savefig(out_fig, dpi=300, bbox_inches='tight')
plt.close()

print(f"✅ 排版优化图已保存: {out_fig}")
