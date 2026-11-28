# PRDBE-V7 图表与代码包检查报告

日期：2026-11-28

## 一、总体结论

原包的文件本身可用，图也齐全，但**不能直接作为一个“每张正文图都有对应可运行代码”的 GitHub 发布包**。问题分三类：

1. **命名与图号脱节**：原文件名（如 `Fig3_fMRI_topological_dead_state.png`）与论文图号（Fig5）不一致，读者无法从文件名判断哪张是正文图。
2. **本机路径与垃圾文件**：所有脚本硬编码 `/Users/zhanglei/Desktop/...`；包内有 `__MACOSX/` 和多层 `.DS_Store`；`final_hysteresis.Py` 扩展名大写。
3. **可复现性缺口（Fig9 最严重）**：Fig9 的最终图（面积 ≈ 6×10⁻⁴，p = 0.457）**没有**对应的真实数组和最终脚本；包里的 `fig9_hysteresis_template.py` 用的是模拟数据，而且在 seed=42 下正好跑出同样的 0.0006 / 0.457。该脚本已从公开包移除，单独另存待你核查。其余图的原始/上游数据也未随包提供，这是合理的，但必须在 README 写清楚。**本发布包已把 Fig9 从 `figures/` 移除，暂不随 GitHub 发布；待用全 run 真实数据重跑后再补。**

清理后的包已按论文图号重命名，路径改为 `PRDBE_DATA_DIR`，垃圾文件删除，旧脚本/旧图归入 `legacy/`。**但 Fig9 的缺口不能靠改名解决：需要你补真实数组并重跑，或明确说明这张图的性质。**

## 二、已完成的清理

- 删除 `__MACOSX/` 与全部 `.DS_Store`。
- 9 张正文图按 Fig1–Fig9 重命名；1 张早前参数图命名为 `sensitivity_hysteresis_early_params.png`；4 张早期诊断图移入 `legacy/figures/`。其中 Fig9 已从公开包移除，暂不发布。
- 8 个最终脚本（fig1–fig8）按图号重命名；9 个迭代/诊断脚本移入 `code/legacy/`；Fig9 的 mock 模板单独处理（见下）。
- `final_hysteresis.Py` → 先改名为 `fig9_hysteresis_template.py`，加警告后发现其 mock 数据正好复现 Fig9 的 0.0006 / 0.457，因此**从公开包移除**，单独另存为 `fig9_hysteresis_template_DO_NOT_PUBLISH.py`。
- 所有脚本的本机绝对路径改为 `PRDBE_DATA_DIR`，输出默认写到 `figures/`。
- 新增 `README.md`、`requirements.txt`、`.gitignore`、`data/README.md`、`figures/README.md`、`code/legacy/README.md`、`legacy/figures/README.md`。
- 所有脚本通过 `python -m py_compile` 语法检查。

## 三、图号对照

| 论文图号 | 新文件名 | 新脚本名 |
|---|---|---|
| Fig1 | `figures/Fig1_EEG_binocular_hysteresis.png` | `code/fig1_EEG_binocular_hysteresis.py` |
| Fig2 | `figures/Fig2_EEG_hysteresis_phase_space.png` | `code/fig2_EEG_hysteresis_phase_space.py` |
| Fig3 | `figures/Fig3_ECoG_memory_kernel.png` | `code/fig3_ECoG_memory_kernel.py` |
| Fig4 | `figures/Fig4_ECoG_evoked_response.png` | `code/fig4_ECoG_evoked_response.py` |
| Fig5 | `figures/Fig5_fMRI_topological_dead_state.png` | `code/fig5_fMRI_topological_dead_state.py` |
| Fig6 | `figures/Fig6_dual_brain_shared_field.png` | `code/fig6_dual_brain_shared_field.py` |
| Fig7 | `figures/Fig7_cross_brain_ROI_heatmap.png` | `code/fig7_cross_brain_ROI_heatmap.py` |
| Fig8 | `figures/Fig8_deltaA_vs_FC.png` | `code/fig8_deltaA_vs_FC.py` |
| Fig9 | **未包含（暂不发布）** | 无最终脚本；mock 模板已从公开包移除 |
| 早前参数敏感性图（附录 A.3） | `figures/sensitivity_hysteresis_early_params.png` | `code/fig7_cross_brain_ROI_heatmap.py` 附带生成 |

## 四、必须注意的问题（按严重程度）

### 1. Fig9 的最终图无法由包内数据复现（最重要）

- 论文 Fig9：面积 ≈ **6×10⁻⁴**，置换检验 **p = 0.457**。
- 原包内 `fig9_hysteresis_template.py`：**模拟数据**；seed=42 时输出面积 0.0006、p=0.457，与最终图的数值完全一致，模板布局也几乎相同。这不是普通模板，公开会引发“Fig9 是否由模拟数据生成”的质疑，因此已从公开包移除。
- 包内 `data/derived/v7_hysteresis_results.npz`：含 `all_fc` / `all_deltaA`（各 628 点）；按脚本默认 15 bin、σ=2 计算，面积 ≈ **0.002834**，对应的是早前参数集，而不是 Fig9 的 0.0006。
- `data/derived/v7_hysteresis_bootstrap.npz`：`orig_area = 0.002834`，`p_value = 0.968`；这是 **bootstrap** 的 p 值，不是 `sensitivity_hysteresis_early_params.png` 图例里的 **surrogate p = 0.415**，也不是 Fig9 的 0.457。

也就是说，包里同时存在 **0.0006 / 0.0028 / 0.0033** 三个面积数字，以及 **0.415 / 0.457 / 0.968** 三个 p 值，分别来自不同的参数/检验组合。读者如果对照代码和数据，一定会发现对不上。

**本包处理：** `figures/Fig9_hysteresis_surrogate.png` 已移出公开包，暂不随 GitHub 发布；`figures/` 只保留 Fig1–Fig8 和早前参数敏感性图。待用全 run 真实数据重跑后，再把新 Fig9 补进 `figures/` 并更新 README / CHECK_REPORT。

**建议：**
- 首选：把生成 Fig9 的真实 `all_fc` / `all_deltaA` 数组和确切参数补进 `data/derived/`，把脚本改成读真实数据并重跑 Fig9；同时确认该图不是由 mock 数据生成。
- 如果 Fig9 确由 mock 数据生成：必须用真实数据重新生成，不能只改图注或 README 措辞；否则这张图不应作为实证结果发表。
- 如果最终图确实来自另一套未打包的真实参数：在 README 明确写清参数与数据位置，并只把包内的 `sensitivity_hysteresis_early_params.png` 标为早前参数敏感性图，不声称“所有图可由本包复现”。

### 2. Fig1 / Fig5 的上游结果文件未打包

- Fig1 脚本读 `all_trials_hysteresis_results.npz`，包内没有。
- Fig5 脚本读 `fmri_topology_fast_results.npz`，包内没有。

图和脚本都在，但没有中间结果，clone 后不能直接跑。README 已注明。

### 3. Fig2 缺原始 EEG `.mat`

`fig2_EEG_hysteresis_phase_space.py` 需要 `*riv_12.mat`；包内没有。脚本原来是在整个 Desktop 地毯式搜索，现已改为只搜索 `data/eeg_binocular/`。

### 4. Fig3 / Fig4 缺原始 FIF 与事件 TSV

`fig4_ECoG_evoked_response.py` 读 `clin_raw.fif`、`prop_raw.fif` 和两套 `*_events.tsv`，并生成 `evoked_clin.fif` / `evoked_prop.fif`；`fig3_ECoG_memory_kernel.py` 再读这两个 evoked 文件。包内既没有原始 FIF，也没有 evoked 中间文件。README 已注明运行顺序：先 fig4，后 fig3。

### 5. Fig6–Fig8 缺 ds004103 原始 BOLD/events

这三个脚本都需要 `data/dual_brain_ds004103/` 下的 `s11A` / `s11B` BOLD 与 events 文件。原始数据未打包是合理的（体量与数据使用条款），但 README 必须给 OpenNeuro ds004103 链接；已加。

### 6. Fig7 的 ROI 索引没有配套标签表

热图横纵轴是 0–44 的索引；论文 4.5 节用文字说明了 Harvard-Oxford 的存活标签顺序，但包里没有 CSV 映射。读者能看图，但很难把“索引 22 = 外侧枕叶”这样的对应关系自动化核对。建议后续补一个 `Fig7_ROI_label_map.csv`（至少含 `index, label, hemisphere`）。

## 五、其他已修正的细节

- `Fig3_fMRI_topological_dead_state.png` 原名带 “Fig3”，但它是论文 **Fig5**；已改名，避免读者误认。
- `v7_hysteresis_bootstrap.png` 是早前参数（0.0028 / p=0.415），不是最终 Fig9；已改名为 `sensitivity_hysteresis_early_params.png`。
- `final_hyperbrain_with_events.png`、`event_related_topological_conditions.png`、`decision_outcome_clean.png`、`v7_topological_emergence_fixed.png` 的 ΔA 符号/事件数与最终 Fig6 不同，已移入 `legacy/figures/`，并在 README 注明“不是正文图”。
- `step01`–`step08` 等迭代脚本已移入 `code/legacy/`，避免与最终脚本混在一起。
- 所有脚本输出改为写 `figures/`，不再写回数据目录；`fig7`/`fig8` 的派生 NPZ 写到 `data/derived/`。
- 所有脚本不再包含 `/Users/zhanglei`。

## 六、上传 GitHub 前的建议清单

1. **Fig9 已暂缓发布**：发布包中已排除 Fig9；下一步补真实数组/脚本并用全 run 数据重跑。若最终图确由 mock 数据生成，必须重新用真实数据生成，而不是只改图注。这是最容易被审稿人/读者抓住的点。新 Fig9 出来前，GitHub 包保持 Fig1–Fig8。
2. 补 Fig1、Fig5 的上游 NPZ（如果允许公开），或在 README 明确“可向作者索取”。
3. 给 Fig7 补一个 ROI 索引-标签 CSV。
4. 在 README 填 Zenodo DOI 与 License；如用 MIT/CC BY，补 `LICENSE` 文件。
5. 如果不想公开 `code/legacy/` 和 `legacy/figures/`，可以删除；保留则在 README 说明“仅 provenance，不是正文图”。
6. 上传前在干净环境跑一次 `pip install -r requirements.txt` 和至少一个不需要原始数据的脚本，确认路径逻辑无误。

## 七、交付物

- 本地工作目录 `PRDBE-V7_release/`；压缩包内根目录为 `PRDBE-V7/`
- `PRDBE-V7_release.zip` — 可直接解压上传的压缩包；**包内不含 Fig9（已暂缓发布）**
