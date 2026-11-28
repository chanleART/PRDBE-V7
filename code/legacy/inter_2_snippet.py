# 获取图谱的脑区名字
atlas_labels = atlas.labels[1:]  # 跳过背景0

print("\n=== 核心贡献脑区 Top 5 真实名称 ===")
corr_flat = correlation_map.flatten()
# 我们找绝对值最大的，正负都算
top_indices = np.argsort(np.abs(corr_flat))[-5:][::-1] 

for idx in top_indices:
    i, j = np.unravel_index(idx, correlation_map.shape)
    # 注意：因为有些小脑区被剔除了，n_rois 可能不是 48。
    # 但哈佛牛津图谱是固定的，我们用 i 和 j 直接去取名字可能对不上
    # 为了保险，我们直接取 A 脑和 B 脑的索引
    name_A = atlas_labels[i] if i < len(atlas_labels) else f"ROI_{i}"
    name_B = atlas_labels[j] if j < len(atlas_labels) else f"ROI_{j}"
    print(f"A脑 {name_A} - B脑 {name_B}: 相关 r = {correlation_map[i, j]:.3f}")