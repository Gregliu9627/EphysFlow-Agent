# EphysFlow-Agent

**Version 2.0.0** · MIT License · Companion AI Research Agent for [`EphysFlow`](https://github.com/Gregliu9627/EphysFlow)

`EphysFlow-Agent` 是一个面向在体电生理（Plexon `.plx`/`.pl2`、SpikeGLX、Open Ephys、NWB、Intan、Blackrock、Neuralynx、SpikeGadgets、EDF 及 `.npy`/`.bin`/`.dat`；单电极、微丝阵列、四极体 Tetrode、高密度 64–384 通道硅电极）的**通用 AI 科研分析技能包（Agent Skill）**。

用户只需在熟悉的 AI 对话框（Antigravity / Claude Code / Codex / Cursor）里提供原始数据文件夹并描述实验设计，AI 即可通过锁定核心 [`EphysFlow`](https://github.com/Gregliu9627/EphysFlow)（`ephysflow>=2.0.0`）完成硬件拓扑对齐、分块流式质控与工频/漂移诊断、连续时间轴余弦过渡窗分选、**强制人工波形审核停机**（全队列统一 `cohort_unit_review.html`）、不可变 `bundle_lock.json` 冻结，以及标准/个性化下游建模与出口统计学校验。

---

## 一、核心科研护栏（不可绕过）

- **零算法分叉（Zero-Fork + AST 静态审计）**：所有滤波、闭环坏通道降级、分域掩膜、显式 CAR/CMR 参考、分选与波形审核均由锁定核心 `ephysflow` 本地执行；下游需要自定义频段前向因果相位或 Spike-Field PPC 时，直接调用锁定 `bundle.compute_event_pre_onset_phases(band_hz=...)` 与 `bundle.compute_spike_field_ppc(bands=...)`（读取锁定的 `lfp_trace_1khz.npz`），绝不重读原始大文件。校验器支持 `--script <custom.py>` 静态 AST 查杀违规 raw 信号导入/读取。
- **硬件先于分选与参考**：绝不根据通道数或名称猜测电极类型或 Tetrode 分组，绝不静默选择 `auto`。
- **强制人工 SUA 审核停机**：到达 `cohort_unit_review.html` / `unit_review.html` 时 AI 规则与底层代码双重拦截，必须由研究者亲自审核（含 `0 µV` 刻度与 `0–25 ms` ISI 直方图）并导出带 SHA-256 绑定的 `curation_overrides.csv` 才能锁定 `bundle_lock.json`。
- **强制出口校验与伪重复审慎提示**：所有标准配方（5 套 `ephys analyze`）、高阶 Playbooks 及 AI 编写的定制脚本（推荐用 `CustomAnalysisWriter` 原子写入）在向研究者汇报前必须通过 [`scripts/validate_custom_analysis.py`](scripts/validate_custom_analysis.py) 的 6 重科学契约检验；以动物级 (`animal_id`) 统计作为主要推荐结论，同时支持保留神经元/通道/记录等亚动物层级探索性检验，并在校验与报告中输出显式 `PSEUDOREPLICATION_CAUTION` 慎重解读提示。

---

## 二、快速安装

```bash
# 1. 安装锁定计算核心 EphysFlow 及依赖
pip install -r requirements.txt
# 若使用本地双仓库源码开发，可改为: pip install -e ../EphysFlow
ephys doctor

# 2. 将技能包链接/克隆至 AI 客户端 Skills 目录
ln -s /path/to/EphysFlow-Agent ~/.agents/skills/ephysflow-agent
# 或 Claude Code: ~/.claude/skills/ephysflow-agent
# 或 Codex CLI  : ~/.codex/skills/ephysflow-agent
```

---

## 三、离线命令行运行内置高阶 Playbooks 与出口校验器

```bash
export SKILL_DIR=/path/to/EphysFlow-Agent

# 1) 重复刺激敏化/适应动力学（逐次试次 & 时间斜率 + 分组首末试次配对检验）
python "$SKILL_DIR/playbooks/repeated_stim_adaptation.py" \
  --derivatives PROJECT/derivatives \
  --output-dir PROJECT/custom_analysis/adaptation \
  --event-name stim --pre-sec 5 --post-sec 5 \
  --baseline-start-sec -5 --baseline-stop-sec 0 \
  --response-start-sec 0 --response-stop-sec 5

# 2) 阶段/药理多尺度滑窗动力学（精确非重叠 epoch 汇总 + t50 / steady_state_delta / plateau_iqr + 可选 Vehicle DiD）
python "$SKILL_DIR/playbooks/phase_sliding_dynamics.py" \
  --derivatives PROJECT/derivatives \
  --output-dir PROJECT/custom_analysis/phase_dynamics \
  --window-s 30 --step-s 30

# 3) 脑区感知 LFP 频段/1/f/无偏耦合(wPLI/PPC/orth-AEC) + 层级因果相位诱发(支持自定义频段) + Spike-Field PPC
python "$SKILL_DIR/playbooks/region_coupling_phase_evoked.py" \
  --derivatives PROJECT/derivatives \
  --output-dir PROJECT/custom_analysis/region_lfp \
  --phase-band-lo 6 --phase-band-hi 10

# 4) 强制出口统计学、溯源与脚本 Zero-Fork AST 校验（任意定制分析汇报前必跑）
python "$SKILL_DIR/scripts/validate_custom_analysis.py" \
  PROJECT/custom_analysis/adaptation \
  --bundle PROJECT/derivatives \
  --script PROJECT/custom_analysis/my_script.py
```

---

## 四、仓库结构

- [`SKILL.md`](SKILL.md) — 精炼总控协议（Zero-Fork + 4 道科研安全门禁）
- [`agents/openai.yaml`](agents/openai.yaml) — Agent 平台发现元数据
- [`references/`](references) — 6 份按需加载专题手册（硬件与参考、QC 与漂移、下游原语与 `CustomAnalysisWriter` API、SUA 审核与表型、LFP/无偏连接性/1 kHz 锁定相位与 PPC、动物级统计与出图）
- [`playbooks/`](playbooks) — 3 套经完整回归测试验证的高阶下游建模模板
- [`scripts/validate_custom_analysis.py`](scripts/validate_custom_analysis.py) — 自定义产出物自动化统计学、溯源与 Zero-Fork AST 出口校验器
- [`tests/`](tests) — Playbook 端到端测试、5 配方校验互通测试与反例回归测试
