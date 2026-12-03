"""Publication artifacts for the original-formula experiment."""
import json
import csv
from pathlib import Path
import numpy as np
import yaml
from finite_suite import PATHS, digest, save_json
from inverse_analysis import predicted_us
from inverse_suite import SHARED


def generate_report(root, manifest, result, rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    selection_path = root/'vector_selection.json'
    selection = json.loads(selection_path.read_text()) if selection_path.exists() else None
    if selection and selection['measurement_sha256'] != result['measurement_sha256']:
        selection = None
    for metric in ('latency', 'bandwidth'):
        fig, axes = plt.subplots(2, 3, figsize=(15, 8.5))
        for ax, (op, path) in zip(axes.flat, PATHS.items()):
            selected = [r for r in rows if r['op'] == op and r['role'] != 'local_scale']
            params = result['paths'][path]['parameters']
            if not selected or not params: ax.set_title(path+' (pending)'); continue
            for color, n in zip(plt.cm.tab10.colors, sorted({r['cores'] for r in selected})):
                group = sorted((r for r in selected if r['cores'] == n), key=lambda r:r['bytes'])
                ds = np.geomspace(min(r['bytes'] for r in group), max(r['bytes'] for r in group), 100)
                ts = [predicted_us(params,dict(op=op,cores=n,bytes=d)) for d in ds]
                ys = ts if metric == 'latency' else n*ds/(1000*np.array(ts))
                ax.plot(ds/1024, ys, color=color, label=f'N={n}')
                for role, marker in (('fit','o'), ('validate','x')):
                    observed = [r for r in group if r['role'] == role]
                    x = np.array([r['bytes'] for r in observed])
                    t = np.array([r['observed_us'] for r in observed])
                    y = t if metric == 'latency' else n*x/(1000*t)
                    ax.scatter(x/1024,y,marker=marker,color=color,s=22)
                # Previous production curve at the same measured coordinates.
                x=np.array([r['bytes'] for r in group]); t=np.array([r['before_us'] for r in group])
                ax.plot(x/1024,t if metric=='latency' else n*x/(1000*t),'--',color=color,alpha=.25)
            ax.set_title(path)
            ax.set_xscale('log', base=2); ax.set_yscale('log')
            ax.set_xlabel('Physical KiB per core'); ax.set_ylabel('Completion time (us)' if metric=='latency' else 'Aggregate decimal GB/s')
            ax.grid(True,alpha=.2); ax.legend(fontsize=7,ncol=3)
        fig.suptitle('Global original-formula candidates | solid: refit; dashed: previous config; o: train; x: validation')
        fig.tight_layout()
        for extension in ('png','pdf'): fig.savefig(root/f'{metric}_comparison.{extension}',dpi=160,bbox_inches='tight')
        plt.close(fig)
    if all(result['paths'][PATHS[op]].get('domain_candidates', result['paths'][PATHS[op]].get('domain_diagnostics_not_applied')) for op in (3,4)):
        fig,axes=plt.subplots(1,2,figsize=(11,4.5))
        for ax,op in zip(axes,(3,4)):
            item=result['paths'][PATHS[op]]
            diagnostics=item.get('domain_candidates', item.get('domain_diagnostics_not_applied'))
            selected=[r for r in rows if r['op']==op]
            for color,n in zip(plt.cm.tab10.colors,sorted({r['cores'] for r in selected})):
                group=[r for r in selected if r['cores']==n]
                params=diagnostics['single_aiv' if n==1 else 'multiple_aiv'].get('parameters')
                if selection:
                    params=selection['paths'][PATHS[op]]['parameters']
                if not params: continue
                ds=np.geomspace(min(r['bytes'] for r in group),max(r['bytes'] for r in group),100)
                ax.plot(ds/1024,[predicted_us(params,dict(op=op,cores=n,bytes=d)) for d in ds],color=color,label=f'N={n}')
                for role,marker in [('fit','o'),('validate','x')]:
                    subset=[r for r in group if r['role']==role]
                    ax.scatter([r['bytes']/1024 for r in subset],[r['observed_us'] for r in subset],color=color,marker=marker,s=18)
            ax.set_title(PATHS[op]);ax.set_xscale('log',base=2);ax.set_yscale('log')
            ax.set_xlabel('Physical KiB per AIV');ax.set_ylabel('Completion time (us)')
            ax.grid(True,alpha=.2);ax.legend(fontsize=7,ncol=3)
        fig.suptitle('Published GM/UB parameters | original formula, N=1 / N>=2' if selection else
                     'Original-formula domain candidates | N=1 / N>=2')
        fig.tight_layout()
        for extension in ('png','pdf'):fig.savefig(root/f'vector_domain_diagnostic.{extension}',dpi=160,bbox_inches='tight')
        plt.close(fig)
    state = json.loads((root/'run_state.json').read_text()) if (root/'run_state.json').exists() else {'attempts': []}
    preview = json.loads((root/'preview.json').read_text()) if (root/'preview.json').exists() else None
    reproduction_root = preview['source_root'] if preview else root
    observations = json.loads((root/'measurements.json').read_text())
    excluded = json.loads((root/'excluded.json').read_text())
    snapshot_arch = yaml.safe_load((root/'reference/950PR_9599.yaml').read_text())
    snapshot_clock = snapshot_arch['clock_freq']
    snapshot_aiv_clock = snapshot_arch.get('aiv_clock_freq', snapshot_clock)
    batch_names = {a['id']: a['batch'] for a in state['attempts']}
    preflight_count = sum('preflight' in batch_names[r['attempt']] for r in observations)
    precision_count = sum(batch_names[r['attempt']].startswith('precision') for r in observations)
    lines = ['# 950PR_9599 原公式 CAModel 重拟合', '',
             f'单组参数验收通过 **{sum(p["quality"]["passed"] for p in result["paths"].values())}/{len(result["paths"])}** 条通路；'
             f'完整校准通过：**{"是" if result["fully_ready"] else "否"}**。{len(state["attempts"])} 次 profiler 启动，'
             f'{len(observations)} 个有效独立 kernel 观测，{len(rows)} 个已测量坐标，{len(excluded)} 个无效采集记录。',
             '', '## 公式与口径', '',
             '`B_total(N,D) = b0 * N**(1-alpha) / (1 + (d0/D)**beta)`，十进制 GB/s。',
             '`T(N,D) = D * N**alpha * (1 + (d0/D)**beta) / (1000*b0)`，单位 µs。',
             '`b0_gbps_per_core` 是模型在 N=1、D→∞ 时的渐近带宽；N 核的总渐近带宽为 `b0*N**(1-alpha)`。'
             '当 alpha=1 时，总渐近带宽恰好等于 b0。不能用统一乘 32 替代重拟合。',
             '如果多个 N 的每核带宽被误当作总带宽拟合，核数因子可以表现为 `alpha_fit = alpha_true + 1`，'
             '而不一定使 b0 缩小 32 倍。仅在固定 N 且固定 alpha 时，该口径错误才等价于把 b0 缩小 N 倍。',
             '每个 kernel 每个物理核只发射一次目标指令；初始化后执行跨核硬件屏障，确保全体核预装载结束才开始测量。'
             '共享通路采用共同窗口 max(end)-min(start)，'
             '核内通路按逐核完成时长、N=1 拟合；多核逐核极值另行验证。'
             '`summed_instruction_us` 仅用于时钟与指令统计校验，不作为测量耗时或拟合输入。流水吞吐不参加拟合。',
             '每个坐标先对独立重复观测取中位数，再等权进行有界 soft-L1 对数耗时最小二乘。'
             '验证坐标从未参加优化。共享通路四参数，核内 alpha 固定为 0（N=1 无法辨识 alpha）。',
             '参数 95% 区间使用训练坐标分层重采样及重复观测重采样；不覆盖公式失配造成的系统误差，'
             '也不包含未测布局与访问模式的外推不确定性。',
             '', '## 实验', '',
             f'预注册 {len(manifest["cases"])} 个独立坐标，基础 {sum(len(b["cases"]) for b in manifest["batches"])} 次 kernel。'
             '共享通路每点 3 次，核内每点 2 次；范围超过 max(5% 中位数, 0.02 µs) 的共享坐标追加到 5、9 次。',
             f'正式数据还复用 {preflight_count} 次通过相同校验的协议检查观测，包含 {precision_count} 次精度追加观测。'
             '这些观测保留原坐标和训练／验证角色；协议检查涉及的坐标可能比基础计划多一次重复。',
             'GM→L1：512 B–512 KiB；GM↔UB：512 B–240 KiB；L1→L0：512 B–64 KiB；'
             'L0C→UB：2–64 KiB，FP32 双 UB 分 M，总字节数按两 UB 合计。LOAD_2D 为 FP16 非转置。',
             'L2 关闭；各核地址互不重叠；UB→GM 预装载和 L0C 初始化计算在目标窗口之前完成。'
             'L0C 逐核核验 MMAD 的 FP16→FP32 类型、完整 M/N/K 尺寸和累加器初始化标志。'
             'GM↔UB 使用直接 intrinsic 并核验实际指令长度，覆盖超过 64 KiB 的物理传输。',
             '无整轮时间或启动次数上限。工具本身接受的单次 application 最大超时为 2880 分钟，设为该最大值。',
             'SoC 为 Ascend950PR_9599，平台文件物理上限 36 AIC / 72 AIV，固定采样矩阵覆盖至 32 AIC / 64 AIV。'
             'AIV 按默认连续布局分配，每组两个；32 AIV 对应 16 组，分析器逐核核验此布局。'
             f'CAModel 时间基准 1800 MHz；采集时架构快照为 AIC {snapshot_clock} MHz、AIV {snapshot_aiv_clock} MHz，'
             '实测微秒不做频率换算。',
             '平台文件 UB 为 248 KiB、L0C 为 256 KiB；采集时架构快照分别为 '
             f'{snapshot_arch["local_mem"]["UB"]} KiB、{snapshot_arch["local_mem"]["L0C"]} KiB。'
             '测量上限采用实际 CAModel 容量约束；UB 路径仅校准至 240 KiB，L0C 路径至 64 KiB。',
             '', '## 单组参数候选验证结果', '',
             '| 通路 | 均值误差 | 最大误差 | ≥64 KiB 最大误差 | 波动坐标 | 状态 |',
             '|---|---:|---:|---:|---:|---|']
    for path,item in result['paths'].items():
        q=item['quality']
        def pct(key): return f'{q[key]:.2%}' if q.get(key) is not None else '缺失'
        status='通过' if q['passed'] else ('待重复验证' if q.get('missing_ids') and len(q['reasons'])==1 else '未达标')
        lines.append(f'| {path} | {pct("validation_mean_error")} | {pct("validation_max_error")} | {pct("large_payload_max_error")} | {len(q.get("noisy_ids",[]))} | {status} |')
    lines += ['', '误差 = |预测−实测| / max(实测, 0.1 µs)，≥64 KiB 使用普通相对误差。'
              '继续沿用均值 ≤10%、最大 ≤20%、大数据点 ≤10%、重复稳定性及核内多核检查；未通过的候选参数不会自动写入配置。',
              '观测中位数只能减小随机波动的影响，不能把明显不稳定的原始采样标记为稳定。', '', '## 参数与公式适配性', '']
    noisy = [r for r in rows if r['range_us'] > max(.05*r['observed_us'], .02)]
    if noisy:
        noise_lines = ['### 重复波动超限的坐标', '',
                       '| 通路 | N | B/核 | 次数 | 最小 µs | 中位 µs | 最大 µs | 范围 µs | 允许范围 µs |',
                       '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for r in noisy:
            noise_lines.append(f'| {r["path"]} | {r["cores"]} | {r["bytes"]} | {r["count"]} | '
                               f'{r["min_us"]:.6f} | {r["observed_us"]:.6f} | {r["max_us"]:.6f} | '
                               f'{r["range_us"]:.6f} | {max(.05*r["observed_us"],.02):.6f} |')
        noise_lines += ['', '这些观测已通过原始产物校验，仍保留在数据集中；波动超限会阻止相应通路通过验收。', '']
        lines[-2:-2] = noise_lines
    peak_lines = ['## 最大核数的实测带宽', '',
                  '| 通路 | 实际核数 | KiB/核 | 共同窗口 µs（中位数） | 总有效 GB/s |',
                  '|---|---:|---:|---:|---:|']
    for op in SHARED:
        candidates=[r for r in rows if r['op']==op]
        if not candidates: continue
        n=max(r['cores'] for r in candidates)
        for r in sorted((r for r in candidates if r['cores']==n and
                         r['bytes'] in (65536,max(p['bytes'] for p in candidates))),key=lambda r:r['bytes']):
            peak_lines.append(f'| {PATHS[op]} | {n} | {r["bytes"]/1024:g} | {r["observed_us"]:.6f} | {n*r["bytes"]/(1000*r["observed_us"]):.3f} |')
    peak_lines += ['', '这是所测有限 D 的单次有效带宽，不直接等同于 D→∞ 参数。'
                   'GM→L1 的 N=32 是 32 AIC；GM↔UB 的 N=64 是 64 AIV（32 个 AIC 组）。', '']
    lines[-2:-2] = peak_lines
    lines += ['| 通路 | b0 GB/s/核 | alpha | d0 B | beta |',
              '|---|---:|---:|---:|---:|']
    for path,item in result['paths'].items():
        p=item['parameters']
        if p:
            lines.append(f'| {path} | {p["b0_gbps_per_core"]:.8g} | {p["core_alpha"]:.8g} | {p["d0_bytes"]:.8g} | {p["data_beta"]:.8g} |')
    lines += ['', '上表为单组参数候选；是否写入正式配置取决于上方验收结果。', '']
    for path,item in result['paths'].items():
        bound=item.get('validation_core_power_law')
        if bound and bound['minimum_symmetric_relative_error']>.1:
            lines += [f'{path} 的独立验证数据在 D={bound["bytes"]/1024:g} KiB、N={bound["cores"]} 时，'
                      f'任何一组原公式参数的最大普通相对误差至少为 **{bound["minimum_symmetric_relative_error"]:.2%}**。'
                      '这是由核数幂律要求推导的下界，独立于拟合算法；验证点仍未用于优化。', '']
    for path,item in result['paths'].items():
        lines += [f'### {path}', '', '```json', json.dumps(item,indent=2,ensure_ascii=False), '```', '']
    lines += ['原公式要求 `T(N2,D)/T(N1,D)` 与 D 无关。separability 项比较相同核数下两个数据量的比值；'
              '理想交叉比应为 1。其误差下界独立于优化器和参数，显著偏离时说明公式本身不能同时覆盖这些观测。',
              '`core_power_law` 与 `validation_core_power_law` 分别对训练、验证数据检查固定 D 时 log(T) 是否为 log(N) 的直线；'
              '三种核数的偏离给出任何该公式参数都无法突破的最大普通相对误差下界。',
              '具体地，令 `w=log(N2/N1)/log(N3/N1)`、'
              '`g=|log(T2)-(1-w)*log(T1)-w*log(T3)|`。任意一组参数的最大普通相对误差 '
              '`e >= tanh(g/2)`；JSON 同时保留三点原始中位数、w 与 g，可直接复核该下界。',
              'GM↔UB 的 `domain_candidates`（历史字段名 `domain_diagnostics_not_applied`）分别在单 AIV、多 AIV 范围内使用原公式拟合，'
              '只使用训练坐标。默认作为候选保留；显式 `apply --select-best-vectors` 可按最终验证数据选择发布版本，记录在 `vector_selection.json`。',
              '', '## 产物与复现', '',
              '- `raw/`：命令、日志、实际配置、逐核 trace 和指令 CSV。',
              '- `measurements.csv/json`：每一次有效独立观测；`derived/`：逐核时长、启动时间、原始哈希。',
              '- `points.csv/json`：坐标的中位数、范围、MAD、全部重复耗时。',
              f'- [拟合与验证 CSV]({root}/fit_comparison.csv)、[质量与参数 JSON]({root}/fit_quality.json)、候选 YAML；候选不等于已发布。',
              f'- [耗时对照图]({root}/latency_comparison.png)、[带宽对照图]({root}/bandwidth_comparison.png)，另有同名 PDF。',
              f'- [GM/UB 分域曲线]({root}/vector_domain_diagnostic.png)；存在有效选型记录时显示已发布参数。',
              '- `applied.json`（若存在）：通过验收并实际更新的路径。四条 L2 曲线本轮未重新校准。',
              '', '```bash',
              'PY=/home/zsh/code/.runtime/tilesim-tests-20260907/bin/python',
              f'OUT={reproduction_root}', 'cd /home/zsh/code/tilesim',
              '$PY scripts/calibration/a5_camodel/inverse_suite.py run --output "$OUT"',
              '$PY scripts/calibration/a5_camodel/inverse_suite.py fit --output "$OUT"',
              'cp -n "$OUT/reference/performance_950PR_9599.yaml" "$OUT/calibrated.yaml"',
              '$PY scripts/calibration/a5_camodel/inverse_suite.py apply --output "$OUT" --apply-target "$OUT/calibrated.yaml"', '```', '',
              '适用范围仅为本轮连续、对齐、指定格式的单次搬运；不代表持续吞吐、非连续 stride、转置、缓存命中或不同拓扑。']
    if 'collection_minutes' in state:
        lines += ['', f'实际采集历时：{state["collection_minutes"]:.2f} 分钟。']
    legacy_path=root/'reference/git_head_performance_950PR_9599.yaml'
    if legacy_path.exists():
        from finite_analysis import configured_gbps
        legacy=yaml.safe_load(legacy_path.read_text())['bandwidth']['paths']
        lines += ['', '## 更早的原公式配置对照', '',
                  '主图虚线是本轮开始时的配置快照，其中四条路径已使用上一轮启动耗时模型。'
                  '下表另外对照 Git HEAD 中更早的原公式参数；使用本轮相同 N、D，便于判断是否能统一乘 32。', '',
                  '| 通路 | N | KiB/核 | 旧原公式 GB/s | 本轮实测 GB/s | 实测/旧预测 |',
                  '|---|---:|---:|---:|---:|---:|']
        for op,path in PATHS.items():
            selected=[r for r in rows if r['op']==op and (op in SHARED or r['cores']==1)]
            if not selected: continue
            p=max(selected,key=lambda r:(r['cores'],r['bytes']))
            n=p['cores'] if op in SHARED else 1
            old= configured_gbps(legacy[path],dict(burst=1,burst_len=p['bytes'],core_count=n))
            measured=n*p['bytes']/(1000*p['observed_us'])
            lines.append(f'| {path} | {n} | {p["bytes"]/1024:g} | {old:.3f} | {measured:.3f} | {measured/old:.2f} |')
        lines += ['', '核内路径按运行时单核口径比较。不同路径的比例不同；'
                  '仅凭旧参数无法证明最早 CSV 的采集口径。生成 Git HEAD 参数的原始 CSV 未恢复，不能把该历史原因当作已核实事实。']
    streaming = root/'reference/historical_streaming_reference.csv'
    if streaming.exists():
        lines += ['', '## 历史持续吞吐对照（不参与本轮拟合）', '',
                  '| 通路 | AIC/AIV 数 | KiB/核/次 | 每核次数 | 总 GB/s |',
                  '|---|---:|---:|---:|---:|']
        with streaming.open() as f:
            for row in csv.DictReader(f):
                lines.append(f'| {row["path"]} | {row["cores"]} | {int(row["bytes"])/1024:g} | {row["repeats"]} | {float(row["aggregate_gbps"]):.3f} |')
        lines += ['', '这些是此前审计与有限时间实验中的流水测量，采集协议与本轮同步后单次 COPY 不同；'
                  '仅作吞吐量级对照，不能作为本轮延迟验证。CSV 保留原始 trace 路径。']
    evidence=root/'reference/protocol_evidence.json'
    if evidence.exists():
        e=json.loads(evidence.read_text())
        lines += ['', '## 与上一轮采集的差异', '',
                  f'上一轮 UB→GM 64 AIV、64 KiB/核样本中，其他核预装载结束时间为 {e["preload_end_us"]:.6f} µs，'
                  f'最早目标指令开始于 {e["first_target_us"]:.6f} µs，跨核重叠 {e["cross_core_overlap_us"]:.6f} µs。'
                  '每核的局部 flag 只能保证自身依赖，不能排除该跨核读写竞争。',
                  '本轮使用全核硬件屏障，分析器核验全体预装载和目标共同窗口不重叠。'
                  '此前未同步的单次数据与流水数据只作诊断，不与本轮同步数据混合拟合。']
    applied_path = root/'applied.json'
    if applied_path.exists():
        applied = json.loads(applied_path.read_text())
        if applied.get('measurement_sha256') == result.get('measurement_sha256'):
            lines += ['', '## 正式配置写入结果', '',
                      '已写入：'+('、'.join(applied['paths']) or '无')+'。',
                      '未达标并保留旧参数：'+('、'.join(applied.get('retained', [])) or '无')+'。',
                      f'配置：[performance_950PR_9599.yaml]({applied["target"]})；'
                      f'文件 SHA-256：`{applied["sha256"]}`。',
                      '带宽参数写入操作不修改四条 L2、Cube 配置和架构时钟。']
    if selection:
        lines += ['', '## GM/UB 按误差选型发布', '',
                  '按用户要求，在已保存的首轮与完整采样候选中选择最终验证坐标平均误差最小的一版；'
                  '最大误差用于同均值时排序。单 AIV／多 AIV 各用原公式，`single_core` 参数只在 N=1 时生效。',
                  '验证数据已用于版本选择，因此下表是选型复核误差；重复波动记录仍保留，不宣称通过全部严格验收门槛。', '',
                  '| 通路 | 所选版本 | 平均误差 | 最大误差 | ≥64 KiB 最大误差 |',
                  '|---|---|---:|---:|---:|']
        for path,item in selection['paths'].items():
            lines.append(f'| {path} | {item["name"]} | {item["validation_mean_error"]:.2%} | '
                         f'{item["validation_max_error"]:.2%} | {item["large_payload_max_error"]:.2%} |')
        lines += ['', f'[全部候选对比]({root}/vector_candidate_comparison.csv) · [所选参数及来源]({root}/vector_selection.json)。',
                  '', '```bash', 'cd /home/zsh/code/tilesim',
                  '/home/zsh/code/.runtime/tilesim-tests-20260907/bin/python scripts/calibration/a5_camodel/inverse_suite.py '
                  f'apply --output "{root}" --apply-target "{root}/calibrated.yaml" --select-best-vectors', '```']
    validation = root/'VALIDATION.md'
    if validation.exists():
        lines += ['', '## 代码和配置验证', '', '以下为该运行保存的验证记录。', '', validation.read_text().strip()]
    publication_validation = root/'vector_publication_validation.md'
    if selection and publication_validation.exists():
        lines += ['', '## 本次 GM/UB 发布验证', '', publication_validation.read_text().strip()]
    if preview:
        lines[2:2] = ['**首轮预览：独立重复测量尚未完成，不可据此发布正式配置。**',
                      f'完整采集仍在 `{preview["source_root"]}` 继续。', '']
    (root/'REPORT.md').write_text('\n'.join(lines)+'\n')
    save_json(root/'reference_sha256.json', {str(p.relative_to(root)):digest(p) for p in (root/'reference').rglob('*') if p.is_file()})
