"""Generate and optionally execute the SQ rotation benchmark notebook."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys

import nbformat
from nbclient import NotebookClient

HERE = Path(__file__).resolve().parent
PYTHON = Path(r'D:\Applications\Anaconda3\envs\qutip_new\python.exe')
NOTEBOOK = HERE/'sq_rotation_jiang.ipynb'
FIGURES = (6, 7, 8, 9, 10, 11, 14, 15)


def paper_captions():
    source = (HERE/'jiang_figure_notes.md').read_text(encoding='utf8')
    sections = re.split(r'(?m)(?=^### 图 \d+\b)', source)
    captions = {}
    for section in sections:
        match = re.match(r'### 图 (\d+)\b', section)
        if match:
            number = int(match[1])
            if number in captions:
                raise ValueError(f'Duplicate caption for Jiang figure {number}')
            captions[number] = section.strip()
    if set(captions) != set(FIGURES):
        raise ValueError(f'Expected captions for figures {FIGURES}, got {tuple(captions)}')
    return captions


def build():
    md = nbformat.v4.new_markdown_cell
    code = nbformat.v4.new_code_cell
    cells = [md(r"""# 单比特旋转的相位与强度噪声

用 Jiang 等的带限白频噪、Gaussian 伺服峰和带限白 RIN 重现原文门误差扫描，然后把同一随机记录送入 Oxford/GTRI 的两态旋转模型。实测谱部分用 Chao 图 7 和 hifi 729 光纤延迟谱计算 GTRI 两种单比特旋转的原工作点误差。Rabi 扫描在 $10\,\mathrm{kHz}$ 至 $10\,\mathrm{MHz}$ 比较 Alice lock、729 lock proxy、Chao feedback+feedforward 和 hifi 729 lock。各组分别计算拟合谱滤波、原谱滤波和离子模型 Monte Carlo 不保真度。

原文图 6–11、14–15 采用计算基态输入的态保真度。实测谱计算另给固定离子参考系的 Haar 平均门误差，以区分布居误差和相位误差。完整推导和原文公式位置见 [jiang_sq_noise.pdf](jiang_sq_noise.pdf)。[Jiang 等，PRA 107, 042611](https://doi.org/10.1103/PhysRevA.107.042611)
"""),
    code("""%matplotlib inline
import html
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from IPython.display import display, HTML
import jiang_benchmark as paper
import measured_sq_noise as measured
import phase_rabi_scan as scan

# Set False to use the checked sweep and measured-data caches.
RECOMPUTE = True
benchmark = paper.run_benchmark() if RECOMPUTE else paper.load_benchmark()
measured_result = measured.compute_result() if RECOMPUTE else measured.load_result()
verification = paper.verify_benchmark(benchmark)
assert verification['all_passed']
print('Paper benchmark settings:', sum(map(len,benchmark['figures'].values())))
print('Trajectories per benchmark setting:', benchmark['n_mc'])
print('Maximum production solver replay error:', verification['max_production_replay_error'])

def show_rows(rows, columns):
    # Ordered keys may have a separate display name.
    def cell(value):
        return f'{value:.6g}' if isinstance(value,float) else html.escape(str(value))
    fields = [(item,item) if isinstance(item,str) else item for item in columns]
    header = ''.join(f'<th>{html.escape(title)}</th>' for key,title in fields)
    body = ''.join('<tr>' + ''.join(f'<td>{cell(row[key])}</td>' for key,title in fields) + '</tr>'
                   for row in rows)
    display(HTML(f'<table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table>'))
"""),
    md(r"""## 原文参数扫描与动力学

Jiang 的 $S_{\delta\nu}^{(2)}$ 和 $S_r^{(2)}$ 为双边谱。正频小带的功率是 $P_j=S^{(2)}(f_j)\Delta f$，时序余弦幅值为 $2\sqrt{P_j}$，与项目的单边谱合成 $\sqrt{2\int_{\mathcal B_j}S^{(1)}\,df}$ 一致。频噪先经 $S_\phi^{(2)}=S_{\delta\nu}^{(2)}/f^2$ 换算，再把时域相噪写入固定参考系的耦合指数。

单光子用 Jiang 式 (102)–(104) 的两态旋转。两光子相噪用式 (89)、(105)–(107) 的阶梯三态传播，同时以两支相位之和构造两态对照。有限中间态失谐、白频噪有限带宽与伺服峰宽可在弱噪零点附近留下残余。RIN 图根据式 (130)、(134)、(139) 生成和传播，对照组使用精确的单场平方根或双场乘积。批量 SU(2) 结果还用两份生产代码作逐轨迹复算。

各图的 Markdown 说明紧挨绘图单元，标明噪声类型、横轴的定义、原文式号、参数取值及原文图注与正文之间的差异。红色和绿色分别绘制 Jiang 动力学与离子动力学的模拟均值及其 $\pm1\sigma$ 样本标准差阴影。阴影在对数纵轴下缘截断。图 11 保留理论曲线与模拟均值。
""")]
    captions = paper_captions()
    for figure in FIGURES:
        cells.append(md(captions[figure]))
        cells.append(code(f'paper.plot_benchmark(benchmark, {figure})\nplt.show()'))
    cells.extend([
        md(r"""## 实测谱拟合与实际旋转

Alice 给 Oxford Raman 两臂差相位，tr_dat0011/12 给 GTRI 单光学相位代理。hifi 729 光纤延迟谱的定标及原工作点结果见下方专节。由光学 SSB $L(f)$ 得 $S_\phi^{(1)}=2\,10^{L(f)/10}$ 和 $S_{\delta\nu}^{(2)}=f^2S_\phi^{(1)}/2$。Alice 已包含差相位的共模抵消。频率噪声以 Jiang 式 (39) 的白噪底加至多两个对称 Gaussian 峰拟合。对数频率等权拟合对数 PSD，并以 BIC 选择峰数。RIN 用式 (138) 的带限白模型，匹配原谱的方差及第二频率矩，再取 $h_I=\sigma_r^2/(2f_c)$。完整的实测谱积分和动力学也并列计算。GTRI 的两张 729 RIN 表及双比特模型采用的 393 代理分别列出。

固定离子系中，令 $T=\alpha/\Omega$、$B(f)=\int_0^T e^{i2\pi ft}dt$、$C(f)=\int_0^T e^{i2\pi ft}\cos(\Omega t)dt$。相噪对计算基态的弱噪误差是

$$
\epsilon_{\phi,z}=\frac{\Omega^2}{4}\int_0^\infty S_\phi^{(1)}(f)|C(f)|^2\,df.
$$

RIN 令 $A=1+\beta r+O(r^2)$，Oxford 共强度两束 $\beta=1$，GTRI 单场 $\beta=1/2$。面积噪声的弱噪误差为

$$
\epsilon_{r,z}=\frac{\Omega^2\beta^2}{4}\int_0^\infty S_r^{(1)}(f)|B(f)|^2\,df.
$$

Haar 平均的幅噪误差乘 $2/3$，相噪将 $|C|^2$ 换成 $2(|C|^2+|D|^2)/3$，其中 $D$ 以 $\sin(\Omega t)$ 取代余弦。准静态 RIN 误差为 $\alpha^2\beta^2\sigma_r^2/4$。数值传播采用 $\chi_{\rm cmd}-\phi(t)$ 作为旋转轴角，并使用精确 RIN 映射。制备和末次 $R_x(\pi/2)$ 使用相同设置，内部翻转为 Oxford $R_x(\pi)$、GTRI $R_y(\pi)$。这里只评价单次旋转。

在相同转角、噪声谱和 Rabi 频率下，改变赤道轴只会对整套哈密顿量与理想门作一次固定 $Z$ 旋转共轭，两个下表指标都具有这个对称性。比如相同驱动下 $R_y(\pi/2)$ 的表值等于 $R_x(\pi/2)$。表中显式标出用于各自实验时序的方向。这里的光学旋转模型适用于赤道轴。另行合成的 $Z$ 门需要按自身实际控制序列传播。
"""),
        md(r"""### 实测谱图的坐标与线型

相噪图横轴为距载波的傅里叶偏频 $f$（Hz），纵轴为按 Jiang 式 (39) 表示的双边频率噪声 PSD $S_{\delta\nu}^{(2)}$（$\mathrm{Hz^2/Hz}$）。RIN 图横轴同样为偏频，纵轴为相对强度波动 $r=\delta I/I$ 的单边 PSD。实线是仪器数据转换结果，虚线是相应拟合。相噪只使用测量支持带，RIN 的等效矩形谱截止频率按式 (138) 与测量谱矩确定。
"""),
        code("""fits = {(item['scheme'],item['label']): item for item in measured_result['spectra']}
for component in ('phase','rin'):
    fig, axes = plt.subplots(1,2,figsize=(12,4.6),layout='constrained')
    for ax, (scheme, entries) in zip(axes,measured.measured_inputs().items()):
        for kind, label, spectrum in entries:
            if kind != component or label in measured.HIFI_LABELS.values():
                continue
            f, psd = spectrum.frequency_hz, spectrum.psd
            fit = fits[scheme,label]['fit']
            if component == 'phase':
                model = measured.JiangPhaseFit(**fit).frequency_psd_two_sided(f)
                ordinate = f*f*psd/2
            else:
                model = 2*fit['h_I_two_sided_per_Hz']*np.ones_like(f)
                model[f>fit['f_c_Hz']] = np.nan
                ordinate = psd
            (line,) = ax.loglog(f[f>0],ordinate[f>0],label=label)
            ax.loglog(f[f>0],model[f>0],'--',color=line.get_color())
        ylabel = r'Two-sided frequency PSD (Hz$^2$/Hz)' if component=='phase' else r'One-sided RIN (1/Hz)'
        ax.set(title=f'{scheme}: solid data, dashed Jiang model',xlabel='Offset frequency (Hz)',ylabel=ylabel)
        ax.grid(alpha=.22,which='both')
        ax.legend(fontsize=8)
    plt.show()
"""),
        md(r"""### 原工作点与误差读表法

记 $U_0=R_a(\alpha)$ 为命令的理想旋转，$U_\xi$ 为噪声记录 $\xi$ 下的旋转，$W_\xi=U_0^\dagger U_\xi$ 是理想门绘景中的误差算符。两张表分别采用以下输入态：

**计算基态不保真度**固定输入为 $|\downarrow\rangle$，即 $Z$ 本征态。对每条记录计算

$$
F_z(\xi)=|\langle\downarrow|W_\xi|\downarrow\rangle|^2
=|\langle\psi_{\rm id}|\psi_\xi\rangle|^2,\qquad
|\psi_{\rm id}\rangle=U_0|\downarrow\rangle,\quad
|\psi_\xi\rangle=U_\xi|\downarrow\rangle .
$$

对应 $\pi$ 翻转时，这就是翻到另一基态的布居概率。对应 $\pi/2$ 时，理想输出是固定相位的叠加态，布居相等仍可能有相位误差。在隔离且无泄漏的两能级模型中，$\lvert W_{\downarrow\downarrow}\rvert=\lvert W_{\uparrow\uparrow}\rvert$，所以改用另一计算基态给出同一数值。

**Haar 平均门不保真度**对 Bloch 球上的所有纯态输入均匀平均。对每条记录，使用双份态矩恒等式 $\int(\lvert\psi\rangle\langle\psi\rvert)^{\otimes 2}\,\mathrm d\psi=(I+\mathrm{SWAP})/6$，得到

$$
F_{\rm Haar}(\xi)=\int\mathrm d\psi\,|\langle\psi|W_\xi|\psi\rangle|^2
=\frac{2+|\operatorname{Tr}W_\xi|^2}{6}.
$$

这是无泄漏酉单比特门的公式。这里先对**初态**平均，再对**噪声轨迹**平均。两张表的离子 MC 列均为 $1-\mathbb E_\xi[F(\xi)]$，使用 512 条轨迹与 512 个谱带。[Jiang 附录 A](https://doi.org/10.1103/PhysRevA.107.042611) · [Nielsen 的平均门保真度公式](https://arxiv.org/abs/quant-ph/0205035)

例如把小的酉误差写成 $W_\xi\simeq\exp[-i\mathbf a_\xi\cdot\boldsymbol\sigma/2]$。沿 Bloch 向量 $\mathbf n$ 的输入误差为 $(|\mathbf a_\xi|^2-(\mathbf a_\xi\cdot\mathbf n)^2)/4$。计算基态只看到 $(a_x^2+a_y^2)/4$，Haar 平均则为 $|\mathbf a_\xi|^2/6$。若 $\pi$ 脉冲的赤道旋转轴偏离命令角 $\theta$，误差算符为 $e^{\pm i\theta Z}$，因此 $1-F_z=0$，而 $1-F_{\rm Haar}=2\sin^2\theta/3$。这解释了某些相噪下布居误差很小、平均门误差仍大的现象。

| 列名 | 物理含义 |
|---|---|
| 方案 | Oxford 双光子 Raman 或 GTRI 单光子 729 nm E2 |
| 噪声谱 | 该行单独注入的实测谱。Alice 为两臂差相位，tr_dat 为 729 相位代理。729 on/off 为 RIN，393 为已有的 RIN 代理 |
| 实际脉冲 | $R_a(\alpha)$ 的实验模型命令轴 $a$ 与转角 |
| Rabi (kHz) | 以普通频率表示的 $\Omega/(2\pi)$ |
| 脉宽 (μs) | 给定转角所需的 $T=\alpha/\Omega$ |
| 拟合谱滤波 1−F | 相噪用拟合参数重建 $S_\phi^{(1)}$，幅噪用拟合的带限 RIN 代入上式所得的弱噪不保真度 |
| 原谱滤波 1−F | 用相同的门滤波公式对原始数据恢复的 PSD 直接积分。与拟合列的差异体现谱压缩改变了与门滤波的重叠 |
| 离子 MC 1−平均 F | 对实际谱合成多条噪声轨迹，使用 Oxford/GTRI 的含时单比特哈密顿量传播，报告逐轨迹平均不保真度 |
| MC 相对偏差 (%) | 同一行、同一指标的离子 MC 与原谱滤波不保真度的绝对差，以原谱滤波结果为分母。计算为 $100\,\lvert\epsilon_{\rm MC}-\epsilon_{\rm raw}\rvert/\epsilon_{\rm raw}$。0% 表示两者相等。原谱滤波为零时记为「—」 |

#### 单门误差与 Bell 制备误差

两种方案的第一个 $\pi/2$ 从 $|\downarrow\downarrow\rangle$ 出发。若仅准备脉冲含噪，且后续理想光力对所有自旋分支闭合运动态，后续净自旋演化是酉的，保持两个自旋态的重叠。每条轨迹的 Bell 保真度为 $F_{z,1}(\xi)F_{z,2}(\xi)$。在两离子读取同一记录且脉冲相同时，序列平均为 $\mathbb E_\xi[F_z^2]$。因此准备脉冲应优先用计算基态指标。

中间 $\pi$ 翻转和末次 $\pi/2$ 通常作用于叠加态或已纠缠的态。Haar 平均能反映计算基态未探测到的轴角误差，可作这两段的单门诊断。如果只扰动末次旋转时其中一个离子，理想待旋转态是最大纠缠态，局域密度矩阵为 $I/2$，因此该条轨迹有 $F_{\rm Bell}=|\operatorname{Tr}(W_\xi)/2|^2$，从而 $1-F_{\rm Bell}=\tfrac32(1-F_{\rm Haar})$。

两离子同受噪声时，Bell 制备对误差方向有自己的权重。例如只给一次集体 $\pi$ 翻转加轴角偏差 $\theta$，且光力对所有分支闭合。准备 $\pi/2$ 使四个分支等权，中间对角光力和理想翻转保持各分支的权重。计算基态的两单门布居均正确，两离子的相对误差为 $e^{\pm i\theta(Z_1+Z_2)}$，于是

$$
F_{\rm Bell}=\left|\frac{e^{2i\theta}+2+e^{-2i\theta}}4\right|^2=\cos^4\theta.
$$

若本模型的全光学 SQ 脉冲共享同一准静态光相位，集体 $Z$ 共轭可以穿过 SDF/ODF。实际序列的末态相对 Bell 相位偏移 $2\theta$，给 $F_{\rm Bell}=\cos^2\theta$。孤立门表中的各项没有包含同源噪声随脉冲的相干积累与抵消。

三种计算方法中，**离子 MC** 对同一孤立脉冲保留了实际谱和非线性相位/幅度映射。**原谱滤波**适合弱噪时分解敏感频段，**拟合谱滤波**可进一步检验谱模型造成的近似。要量化某个单比特门通过实际时序降低的双比特保真度，应把它放入完整序列，逐轨迹演化后对目标 Bell 态取重叠：

$$
\bar F_{\rm Bell}
=\mathbb E_\xi\langle B|\operatorname{Tr}_m\!\left[
U_{\rm seq}(\xi)(|\downarrow\downarrow\rangle\langle\downarrow\downarrow|\otimes\rho_m)
U_{\rm seq}^\dagger(\xi)\right]|B\rangle .
$$

可用相同噪声记录做指定脉冲注入的对照。只在指定脉冲加入噪声时，误差为 $F_{\rm ref}-\bar F_{\rm Bell,only\;pulse}$。若序列已有其他噪声，可比较含该脉冲噪声与关掉该项时的平均值，以保留已有的时序和相关性。[Oxford 序列模拟](../oxford/oxford_gate_error.ipynb) · [GTRI 序列模拟](../GTRI/gtri_gate_error.ipynb)

原工作点沿用两份实验模型中的光学旋转标定。Oxford 的 Raman 值 $61.7319\,\mathrm{kHz}$ 来自原模型的光束与跃迁矩阵元计算，对应实验序列的 Raman 替代实现。Ballance 原序列的回波脉冲用 82 kHz 微波。GTRI 的 $89.2857\,\mathrm{kHz}$ 来自 Clark 报告的 $35.2\,\mu\mathrm s$ 序列减去两段 $12\,\mu\mathrm s$ ODF，再按 SQ 总转角 $2\pi$ 反推。具体值和各脉冲时长都列在表中。[Oxford 工作点](../oxford/oxford_gate_error.ipynb) · [GTRI 工作点](../GTRI/gtri_gate_error.ipynb)
"""),
        code("""def show_pulse_tables(rows):
    common = [('scheme','方案'),('label','噪声谱'),('pulse','实际脉冲'),
              ('rabi_kHz','Rabi (kHz)'),('duration_us','脉宽 (μs)')]
    for metric,title in [('z','计算基态'),('haar','Haar 平均门')]:
        columns = [(f'{metric}_fit','拟合谱滤波 1−F'),
                   (f'{metric}_raw_filter','原谱滤波 1−F'),
                   (f'{metric}_MC','离子 MC 1−平均 F')]
        labeled = []
        for row in rows:
            angle = 'π/2' if np.isclose(row['angle_over_pi'], .5) else 'π'
            raw, mc = row[f'{metric}_raw_filter'], row[f'{metric}_MC']
            labeled.append({**row, 'pulse':f'R_{row["axis"].lower()}({angle})',
                            'rabi_kHz':row['omega_over_2pi_Hz']/1000,
                            **{key:f'{row[key]:.3e}' for key,_ in columns},
                            'mc_relative_error_percent':f'{100*abs(mc-raw)/raw:.2f}%' if raw > 0 else '—'})
        display(HTML(f'<h4>{title}</h4>'))
        show_rows(labeled, common+columns+[('mc_relative_error_percent','MC 相对偏差 (%)')])

show_pulse_tables([row for row in measured_result['rows']
                   if row['label'] not in measured.HIFI_LABELS.values()])
"""),
        md(r"""### Chao 图 7 的相噪数字化与 Jiang 拟合

从本地 Chao 预印本第 8 页图 7 的 PDF 矢量路径读出 free-running、feedback、feedback+feedforward 三条线，以横轴的对数频率刻度和纵轴的 dB 刻度标定路径坐标。CSV 保留频率偏移和单边带相噪读数，同一横坐标的重复顶点在功率域取平均。三条谱均覆盖约 $40\,\mathrm{kHz}$ 至 $10\,\mathrm{MHz}$。绿色干涉仪底噪和灰色前馈附加噪声曲线用于解释测量限制。下图横轴为距光学载波的普通频率 $f$，纵轴为换算后的双边频率噪声 PSD。数字化坐标标定的最大残差约为 $0.076\%$（频率）和 $0.0037\,\mathrm{dB}$（纵轴）。[Chao 图 7 与附录 C](https://arxiv.org/html/2407.19642v2#A3) · [数字化 CSV](../data/chao_2024_fig7_phase_noise.csv) · [提取脚本](digitize_chao_fig7.py)

设图中单边带读数为 $L_{\rm dB}(f)$。对 $f>0$，按 Jiang 式 (2)、(4)、(11) 的双边 PSD 约定，有 $\delta\nu=\dot\phi/(2\pi)$，所以

$$
S_\phi^{(1)}(f)=2\,10^{L_{\rm dB}(f)/10},\qquad
S_{\delta\nu}^{(2)}(f)=\frac{f^2}{2}S_\phi^{(1)}(f)=f^2\,10^{L_{\rm dB}(f)/10}.
$$

$S_\phi^{(1)}$ 的单位是 $\mathrm{rad}^2/\mathrm{Hz}$，$S_{\delta\nu}^{(2)}$ 的单位是 $\mathrm{Hz}^2/\mathrm{Hz}$。用 Jiang 式 (32)、(39) 的白频噪底与式 (39) 的对称 Gaussian 峰拟合

$$
S_{\delta\nu,{\rm fit}}^{(2)}(f)=h_0+
\sum_{j=1}^{n}h_j\left[
e^{-(f-f_j)^2/(2\sigma_j^2)}+e^{-(f+f_j)^2/(2\sigma_j^2)}
\right].
$$

在对数频率网格上最小化对数 PSD 残差，以 BIC 在 $n=0,1,2$ 中选取峰数。拟合谱换回 $2S_{\delta\nu,{\rm fit}}^{(2)}/f^2$ 后，与数字化原谱在同一图示频带积分。前馈曲线在高频处的相噪平台换算后约按 $f^2$ 上升，白频噪底加 Gaussian 峰只能近似这种形状。下图 RMS 残差反映这个近似对整个频带的拟合程度。[Jiang 式 (39)](https://doi.org/10.1103/PhysRevA.107.042611)

图 7 测量的是 Chao 实验的 **1012 nm** 激光。下文把这些相位涨落直接作为 GTRI **729 nm** 驱动的三种假设输入，保持相位 PSD 数值。原文指出约 $920\,\mathrm{kHz}$ 有强度噪声贡献，约 $2\,\mathrm{MHz}$ 以上的 free-running 和 feedback 读数受干涉仪底噪限制，低频端的读数还受臂长锁定影响。计算保留图示频带内的测量值，无底噪扣除和带外外推。[Chao Secs. IV–V 与附录 C](https://arxiv.org/html/2407.19642v2)
"""),
        code("""chao_spectra = measured.chao_measured_inputs()
chao_grids = {condition: scan.phase_filter_grids(spectrum)
              for condition, spectrum in chao_spectra.items()}
fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.8), sharey=True, layout='constrained')
chao_fit_rows = []
for ax, (condition, spectrum) in zip(axes, chao_spectra.items()):
    _, (fit_f, fit_phase), fit = chao_grids[condition]
    f = spectrum.frequency_hz
    ax.loglog(f/1e6, f**2*spectrum.psd/2, lw=1., label='Fig. 7 digitized')
    ax.loglog(fit_f/1e6, fit_f**2*fit_phase/2, '--', lw=1.6, label='Jiang Eq. (39)')
    ax.set(title=spectrum.name.removeprefix('Chao Fig. 7 '), xlabel='Offset frequency (MHz)')
    ax.grid(which='both', alpha=.22)
    chao_fit_rows.append({'name': spectrum.name, 'count': len(f), 'peaks': len(fit.bumps),
                          'floor': f'{fit.white_hz:.3e}', 'error': fit.log_rms_db,
                          'rms': spectrum.rms})
axes[0].set_ylabel(r'Two-sided frequency PSD ($\\mathrm{Hz}^2/\\mathrm{Hz}$)')
axes[0].legend(fontsize=8)
plt.show()
show_rows(chao_fit_rows, [('name', '谱'), ('count', '读图点数'), ('peaks', 'Gaussian 峰数'),
                        ('floor', '白频噪底 h₀ (Hz²/Hz)'), ('error', '拟合 RMS 残差 (dB)'),
                        ('rms', '图示带内相位 RMS (rad)')])
"""),
        md(r"""### hifi 729 光纤延迟相噪与定标

CSV 中是 40 MHz 附近射频拍频的单边带相噪 $L_{\rm RF}$（dBc/Hz）。随数据附带的 MATLAB 脚本给出约 500 m 光纤对应的 $\tau=2.5\,\mu\mathrm s$。拍频相位包含同一激光在 $t$ 与 $t-\tau$ 的相位差，因而频域增益为 $H(f)=1-e^{-i2\pi f\tau}$，功率增益为 $|H|^2=4\sin^2(\pi f\tau)$。激光的单边带相噪、单边相位 PSD 和双边频率 PSD 为

$$
\begin{aligned}
L_{\phi,\rm dB}(f) &= L_{\rm RF,dB}(f)-10\log_{10}|H(f)|^2,\\
S_\phi^{(1)}(f)&=2\,10^{L_{\phi,\rm dB}(f)/10},\\
S_{\delta\nu}^{(2)}(f)&=f^2 S_\phi^{(1)}(f)/2 .
\end{aligned}
$$

原始 RF 数据覆盖 $10\,\mathrm{kHz}$ 至 $2\,\mathrm{MHz}$。对于 $400\,\mathrm{kHz}$ 整数倍附近，在 $|H|<0.5$ 时直接除以增益容易放大底噪或延迟误差。用两端有效点在对数频率–对数 PSD 上插值重建内部缺口（右图虚线），并截到最后一个有效点。首个采样点前与末个有效点后均设为零。原谱滤波和离子 MC 采用相同的重建谱。Jiang 拟合只使用有效数据点，拟合曲线在同一模型带宽内积分。计算未扣除仪器噪声底。尤其 free-running 的带内相位 RMS 较大，定标和随机相位模型均应结合测量条件理解。[锁定原始 CSV](../data/hifi%20729/LOCK%20FIBER%20DELAY%20PHASE%20NOISE.csv) · [未锁定原始 CSV](../data/hifi%20729/FREE%20RUN%20FIBER%20DELAY%20PHASE%20NOISE.csv) · [实验定标脚本](../data/hifi%20729/2024-4-9%20phase%20noise%20measure/phase_noise.m)
"""),
        code(r"""hifi_spectra = measured.hifi_measured_inputs()
hifi_styles = {
    'lock': ('#78399B', '-'),
    'unlock': ('#157453', (0, (4, 2))),
}
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.1), sharex=True, layout='constrained')
for condition, spectrum in hifi_spectra.items():
    color, _ = hifi_styles[condition]
    raw_f, level = measured.hifi.load_raw_trace(condition)
    axes[0].semilogx(raw_f/1e3, level, color=color, lw=1.4, label=spectrum.name)
    f = spectrum.frequency_hz
    level = 10*np.log10(spectrum.psd/2)
    valid = measured.hifi.delay_valid(f)
    axes[1].semilogx(f/1e3, level, '--', color=color, lw=1.2)
    axes[1].semilogx(f/1e3, np.where(valid, level, np.nan), color=color, lw=1.4,
                     label=spectrum.name)
for ax, title in zip(axes, ('Measured RF beat note', 'Delay-corrected optical phase noise')):
    ax.set(title=title, xlabel='Fourier offset (kHz)', ylabel='SSB phase noise (dBc/Hz)')
    ax.grid(which='both', alpha=.2)
axes[0].legend(fontsize=9)
axes[1].legend(handles=[Line2D([], [], color='#545454', ls='-', label='Measured band'),
                        Line2D([], [], color='#545454', ls='--', label='Gap interpolation')],
               fontsize=8)
plt.show()
"""),
        md(r"""#### GTRI 单比特驱动的双边频率噪声谱

七条曲线均按 $S_{\delta\nu}^{(2)}(f)=f^2S_\phi^{(1)}(f)/2$ 换算。729 锁定与未锁定代理覆盖 $1\,\mathrm{kHz}$–$1\,\mathrm{MHz}$，三条 Chao 曲线覆盖约 $40\,\mathrm{kHz}$–$10\,\mathrm{MHz}$，hifi 729 曲线使用已校正光纤时延的谱及内部缺口插值。横轴只画正偏频，双边 PSD 在负频率端镜像对称。[729 锁定代理](../data/tr_dat0011.csv) · [729 未锁定代理](../data/tr_dat0012.csv) · [Chao 图 7](https://arxiv.org/html/2407.19642v2#A3)
"""),
        code(r"""phase_proxies = {label: spectrum for component, label, spectrum in measured.measured_inputs()['GTRI']
                 if component == 'phase'}
comparison = (
    (phase_proxies['729 lock proxy'], '729 lock proxy', '#45454F', '-'),
    (phase_proxies['729 unlock proxy'], '729 unlock proxy', '#45454F', (0, (3, 2))),
    (chao_spectra['free_running'], 'Chao free-running', '#617B25', ':'),
    (chao_spectra['feedback'], 'Chao feedback', '#00728C', (0, (6, 2))),
    (chao_spectra['feedback_feedforward'], 'Chao feedback + feedforward', '#C44716', '-.'),
    *((spectrum, spectrum.name, *hifi_styles[condition])
      for condition, spectrum in hifi_spectra.items()),
)
fig, ax = plt.subplots(figsize=(9.2, 4.2), layout='constrained')
for spectrum, label, color, style in comparison:
    f = spectrum.frequency_hz
    ax.loglog(f/1e3, f**2*spectrum.psd/2, label=label, color=color, ls=style, lw=1.6)
ax.set(title='Frequency noise spectra used for GTRI single-qubit rotations',
       xlabel='Offset frequency (kHz)',
       ylabel=r'Two-sided frequency PSD ($\mathrm{Hz}^2/\mathrm{Hz}$)')
ax.grid(which='both', alpha=.2)
ax.legend(ncol=2, fontsize=8)
plt.show()
"""),
        md(r"""### GTRI 原工作点采用 hifi 729 两条相噪谱

按 GTRI Bell 序列的标定 $\Omega/(2\pi)=89.2857\,\mathrm{kHz}$，首末 $R_x(\pi/2)$ 均长 $2.8\,\mu\mathrm s$，内部 $R_y(\pi)$ 长 $5.6\,\mu\mathrm s$。两种锁定状态各自注入一套相噪。每行的原谱滤波使用定标后相位 PSD，拟合谱滤波使用 Jiang 式 (39)，离子列用 512 条时域记录在固定离子参考系中计算 $1-\mathbb E[F]$。基态和 Haar 平均分别对应指定 $Z$ 本征态和均匀纯态输入。图示频带起点为 $10\,\mathrm{kHz}$，所以所得数值是该带宽内的条件估计。相噪较大时，弱噪滤波和保留完整 $\exp[i\phi(t)]$ 的传播结果可能相差较大。
"""),
        code("""hifi_rows = [row for row in measured_result['rows']
             if row['label'] in measured.HIFI_LABELS.values()]
show_pulse_tables(hifi_rows)
"""),
        md(r"""### GTRI 原工作点采用 Chao 三条相噪谱

沿用 GTRI Bell 序列的 $\Omega/(2\pi)=89.2857\,\mathrm{kHz}$。$R_x(\pi/2)$ 的准备与分析脉冲长 $2.8\,\mu\mathrm s$，中间的 $R_y(\pi)$ 回波脉冲长 $5.6\,\mu\mathrm s$。每条谱独立注入，以 GTRI 的 $H(t)/\hbar=(\Omega/2)[\cos(\chi-\phi(t))X+\sin(\chi-\phi(t))Y]$ 传播单个孤立脉冲。拟合谱和原谱两列用弱噪滤波。离子 MC 列用 512 条原谱轨迹计算 $1-\mathbb E[F]$。基态、Haar 和相对偏差沿用前表定义。完整 Bell 序列的误差还取决于跨脉冲的相噪相关性。[GTRI 工作点](../GTRI/gtri_gate_error.ipynb)

#### 蒙特卡洛时域合成与频带边界

先把单边带相噪 $L_{\rm dB}(f)$ 转为单边相位 PSD $S_\phi^{(1)}(f)=2\,10^{L_{\rm dB}(f)/10}$。图中展示的 $S_{\delta\nu}^{(2)}$ 用于看谱和拟合，生成时序时直接使用 $S_\phi^{(1)}$。在各谱的有效频带内对相位 PSD 作线性插值，在带外将**模型使用的**谱密度设为零：

$$
S_{\phi,\mathrm{used}}^{(1)}(f)=
\begin{cases}
\operatorname{interp}[S_\phi^{(1)}](f), & f_{\min}\le f\le f_{\max},\\
0, & 0\le f<f_{\min}\ \text{或}\ f>f_{\max}.
\end{cases}
$$

- **Chao FB 与 FB+FF** 的数字化频带为 $40.016\,\mathrm{kHz}$ 至 $10.004\,\mathrm{MHz}$，free-running 也采用同一边界。$40.016\,\mathrm{kHz}$ 以下没有图示数据，相位合成从该下限开始。三条 Chao 谱和 729 锁定代理分别生成各自的记录。
- **729 锁定代理**在前面的实测原工作点表和后面的 Rabi 扫描中使用。相位合成只使用 $1\,\mathrm{kHz}$ 至 $1\,\mathrm{MHz}$ 的谱。$1\,\mathrm{MHz}$ 是该输入记录的频带上限，高于它的分量和低于 $1\,\mathrm{kHz}$ 的分量均省略。

把各谱的有效频带划分为 512 个对数频带。对第 $j$ 带先积分得到 $P_j=\int_{\mathcal B_j} S_{\phi,\mathrm{used}}^{(1)}(f)\,\mathrm df$，取带两端的算术中点 $f_j$ 为代表频率。第 $\ell$ 条轨迹的时域相位为

$$
\phi_\ell(t) = \sum_j \sqrt{2P_j}\cos(2\pi f_j t+\vartheta_{j,\ell}),\qquad
\vartheta_{j,\ell}\sim\operatorname{Unif}(0,2\pi).
$$

随机相角独立，因此 $\mathbb E_\ell[\phi_\ell(t)]=0$，且 $\mathbb E_\ell[\phi_\ell(t)^2]=\sum_jP_j$，保留了输入谱的带内相位方差。每个带内分量直接在脉冲的时间网格上求值，其中 $f_j<1/T$ 的分量也保留，会表现为较慢的轴偏移。每条短记录保留其样本均值。当前 Chao 传播步长上限约 $6.25\,\mathrm{ns}$，用于解析约 $10\,\mathrm{MHz}$ 端的振荡。729 原工作点计算采用 $20\,\mathrm{ns}$ 的步长上限。原谱滤波和拟合谱滤波也各自在同一输入的有效频带内比较。带外置零界定的是本次误差预算，真实激光在缺测频段的相噪仍未知。[谱带功率积分与单段合成](../GTRI/noise_model.py) · [Chao 批量单门传播](phase_rabi_scan.py)
"""),
        code("""dynamics, config, omega, pulses = measured.physical_settings('GTRI')
chao_gate_rows = []
for condition, spectrum in chao_spectra.items():
    raw_grid, fit_grid, _ = chao_grids[condition]
    for angle, axis in pulses:
        raw = measured.filter_errors(*raw_grid, omega, angle, 'phase', 1.)
        fitted = measured.filter_errors(*fit_grid, omega, angle, 'phase', 1.)
        errors, _ = scan.phase_pulse_errors(dynamics, config, omega, angle, axis, spectrum)
        mc = errors.mean(axis=0)
        chao_gate_rows.append({
            'scheme': 'GTRI', 'label': spectrum.name,
            'axis': 'Y' if np.isclose(axis, np.pi/2) else 'X', 'angle_over_pi': angle/np.pi,
            'omega_over_2pi_Hz': omega/(2*np.pi), 'duration_us': 1e6*angle/omega,
            **{f'{metric}_{method}': values[j]
               for j, metric in enumerate(('z', 'haar'))
               for method, values in [('fit', fitted), ('raw_filter', raw), ('MC', mc)]},
        })
show_pulse_tables(chao_gate_rows)
"""),
        md(r"""#### Chao FB+FF 剩余误差来自哪个频段

设 $f_R=\Omega/(2\pi)$，脉宽 $T=\alpha/\Omega$，$B_T(f)=\int_0^T\exp(i2\pi ft)\,\mathrm dt$。将矩形脉冲在理想旋转绘景下的余弦和正弦响应写成

$$
C(f)=\frac{B_T(f+f_R)+B_T(f-f_R)}{2},\qquad
D(f)=\frac{B_T(f+f_R)-B_T(f-f_R)}{2i}.
$$

由此可把原谱弱噪不保真度按频段加和。用上文的基态和 Haar 核，对任意图示子带 $\mathcal B$ 计算

$$
\begin{aligned}
\epsilon_{m}(\mathcal B)
 &=\int_{\mathcal B}\frac{2S_{\delta\nu}^{(2)}(f)}{f^2}\,K_m(f)\,\mathrm df,\qquad m=z,\ \mathrm{Haar},\\
K_z(f)&=\frac{\Omega^2}{4}|C(f)|^2,\qquad
K_{\mathrm{Haar}}(f)=\frac{\Omega^2}{6}\bigl(|C(f)|^2+|D(f)|^2\bigr).
\end{aligned}
$$

下表的占比以 FB+FF 图示全带的二阶原谱滤波误差为分母。二阶积分可逐频段归因。最后一列由上表的离子 MC 误差相除，采用保留完整相位指数的传播结果。

| 门和指标 | 约 40–60 kHz 的 FB+FF 误差贡献 | 约 40–80 kHz 的 FB+FF 累计占比 | 离子 MC 改善倍数 $\,\epsilon_{\rm FB}/\epsilon_{\rm FB+FF}$ |
|---|---:|---:|---:|
| $\pi/2$ 基态 | $1.330\times10^{-3}$（93.2%） | 97.4% | 2.09 |
| $\pi/2$ Haar | $1.774\times10^{-3}$（93.2%） | 97.4% | 2.09 |
| $\pi$ 基态 | $1.245\times10^{-3}$（84.3%） | 91.9% | 5.21 |
| $\pi$ Haar | $4.091\times10^{-3}$（92.2%） | 96.8% | 2.21 |

单用反馈时，约 $140\,\mathrm{kHz}$ 的伺服峰靠近 $\pi$ 基态滤波核的峰值 $1.37 f_R\simeq122\,\mathrm{kHz}$，使原谱滤波的 $\pi$ 基态误差由 free-running 的约 $4.33\times10^{-3}$ 升至 $6.99\times10^{-3}$。加前馈后，$120$–$160\,\mathrm{kHz}$ 对 $\pi$ 基态的误差贡献从 $3.69\times10^{-3}$ 降到 $2.14\times10^{-5}$，约降 172 倍。但 $40.016$–$60\,\mathrm{kHz}$ 的贡献只从 $1.273\times10^{-3}$ 降到 $1.245\times10^{-3}$。即使把伺服峰完全消除，仍会留下这部分误差。四个 MC 指标因此改善约 2–5 倍。

低端占主导有两个原因。首先，门响应乘的是相位 PSD，即频率 PSD 乘 $2/f^2$。其次，$\pi/2$ 的基态和 Haar 核在 $f=0$ 分别为 $1/4$ 和 $1/3$，$\pi$ 的 Haar 核在 $f=0$ 为 $2/3$，这些读出对慢轴偏差仍敏感。$\pi$ 基态核在直流为零，但 $40$–$60\,\mathrm{kHz}$ 已对应 $f/f_R\simeq0.45$–$0.67$，处在有限响应区，仍会因脉冲内的轴变化产生布居误差。FB+FF 的频率 PSD 在 MHz 区间重新抬升，但在 $f\gg f_R,1/T$ 时矩形脉冲的 $|C|^2$ 和 $|D|^2$ 受约 $1/f^2$ 的包络压制。图示 $1\,\mathrm{MHz}$ 以上频段在四个指标中的绝对贡献仅约 $10^{-8}$。当前误差主要由图示下沿 **40–60 kHz** 的相噪决定。该归因限于图示频带，$40\,\mathrm{kHz}$ 以下的缺测谱仍可能增加真实门误差。拟合优度的全带 RMS 也不能代替门滤波权重。
"""),
        md(r"""### Rabi 频率如何影响相噪和幅噪误差

固定转角 $\alpha$ 缩短脉冲时，旋转光的相噪滤波窗口随 $\Omega/(2\pi)$ 移动和展宽。因此改变 Rabi 可能避开强谱峰，也可能使滤波响应与峰重叠。Jiang 对足够宽的白**频率**噪声给出的 $\pi$ 门计算态误差随 $1/\Omega$ 下降，见式 (79)。近似准静态的光学**相位**有不同极限。令相位方差为 $\sigma_\phi^2$，从 $C(0)=\sin\alpha/\Omega$ 和 $D(0)=(1-\cos\alpha)/\Omega$ 可得固定相位系下

$$
\epsilon_{\phi,z}\simeq \tfrac14\sin^2\alpha\,\sigma_\phi^2,\qquad
\epsilon_{\phi,\rm Haar}\simeq \tfrac23\sin^2(\alpha/2)\,\sigma_\phi^2 .
$$

因而提高 Rabi 能减小慢相噪在 $\pi$ 门中的布居误差，$\pi/2$ 的输出相位与 $\pi$ 门的 Haar 误差仍可留下有限平台。单光子 GTRI 的 $\phi$ 是 729 光学相位，双光子 Oxford 的 $\phi$ 是两束 Raman 光的差相位。后者的一阶谱是 $S_b+S_r-2\operatorname{Re}S_{br}$，本计算直接使用已包含这项相干性的 Alice 差相位数据。1 MHz 恰在两套相噪测量的高频端，所得改善量取决于这一测量带内的噪声。更高频的实际相噪需要额外数据。

对于 RIN，在固定转角时 $\Omega^2|B(f)|^2=\alpha^2\operatorname{sinc}^2(\pi fT)$，其中 $\operatorname{sinc}x=\sin(x)/x$。短脉冲对高频强度噪声的时间平均减弱，误差可以上升并接近准静态极限。慢 RIN 已经近似常值时，增大 Rabi 对缩放的脉冲面积误差作用小。GTRI 单场 Rabi 乘子为 $\sqrt{1+r}$，$\beta=1/2$。Oxford 的两束同源强度记录给 $\sqrt{(1+r)(1+r)}=1+r$，$\beta=1$。相同相对强度谱、相同转角和脉宽下，Oxford 这一理想关联情形的弱噪面积误差系数是单场的四倍。若两束的噪声相互独立，需改用两束强度涨落和的 PSD，按 Jiang 式 (137) 叠加两支功率。

此前由原工作点提高至 1 MHz 的独立单脉冲对照中，GTRI 锁相代理的 $R_y(\pi)$，离子 Monte Carlo 的计算基态误差从 $9.15\times10^{-3}$ 降至 $1.98\times10^{-3}$，Haar 列却从 $7.92\times10^{-3}$ 升至 $2.61\times10^{-2}$。快驱动下慢光相位仍改变 $\pi$ 门的轴向。Oxford 未补偿的 $R_x(\pi/2)$ 基态误差在 $2.9\times10^{-2}$ 附近，符合共同慢相位平台。两光子的 393 RIN 则使 Oxford 的 $R_x(\pi)$ 计算基态误差从 $1.02\times10^{-4}$ 上升到 $1.91\times10^{-4}$。这些分别是固定输入态的**孤立旋转**结果。整组 Bell 序列还需要按实际时序和同源噪声相关性传播。
"""),
        md(r"""### 锁定相噪下的 Rabi 频率扫描

Oxford 使用 Alice lock 的 Raman 两臂差相位与实际 $R_x(\pi/2)$、$R_x(\pi)$ 控制。GTRI 使用 tr_dat0011.csv 的 729 lock proxy、Chao feedback+feedforward 和 hifi 729 lock 三套输入，对应实际 $R_x(\pi/2)$、$R_y(\pi)$ 控制。每个脉冲保持转角 $\alpha$，连续改变普通 Rabi 频率 $f_R=\Omega/(2\pi)$，脉宽为 $T=\alpha/(2\pi f_R)$。两幅图分别显示计算基态和 Haar 平均门的不保真度，每幅图有 $\pi/2$、$\pi$ 两个面板，横纵轴均为对数轴。蓝色空心圆、深灰色空心方块、橙红色空心三角和紫色空心菱形依次对应上述四种谱。原谱滤波用实线，拟合谱滤波用长虚线，离子 MC 用加标记的点线。

与图 7、10 固定 Rabi 频率而移动伺服峰的做法相比，本节固定实测相噪谱，改变脉冲对同一频谱的响应。令 $u=f/f_R$，$\tau=\Omega t$，滤波核可写成

$$
\begin{aligned}
\mathcal C_\alpha(u)&=\int_0^\alpha e^{iu\tau}\cos\tau\,\mathrm d\tau,\qquad
\mathcal D_\alpha(u)=\int_0^\alpha e^{iu\tau}\sin\tau\,\mathrm d\tau,\\
K_z(u)&=\frac{\lvert\mathcal C_\alpha(u)\rvert^2}{4},\qquad
K_{\rm Haar}(u)=\frac{\lvert\mathcal C_\alpha(u)\rvert^2+\lvert\mathcal D_\alpha(u)\rvert^2}{6},\\
\epsilon_m(f_R)&=\int_{\rm measured\ band} S_\phi^{(1)}(f)\,K_m(f/f_R)\,\mathrm df,\qquad m=z,\ {\rm Haar}.
\end{aligned}
$$

拟合谱积分用上节按 Jiang 式 (39) 拟合的白频噪底与高斯峰，原谱积分用实测或数字化 PSD。积分限于各自的频带，Alice 为 10 Hz–1 MHz，729 代理为 1 kHz–1 MHz，Chao FB+FF 约为 40 kHz–10 MHz，hifi 729 从 10 kHz 到最后一个有效测量点。离子 MC 用各自的原谱生成相位轨迹，并以完整相位因子在固定离子参考系中传播生产模型的单比特载波哈密顿量。每个频点取 512 条轨迹和 512 个谱带，各频点共享随机相位系数并按各自脉宽取样。迹线比较包含各输入频带的差异。例如 $f_R=10\,\mathrm{kHz}$ 时，Chao 的图示带下限已有 $f/f_R\simeq4$，滤波主瓣所覆盖的更低频段没有图示输入。扫到 $10\,\mathrm{MHz}$ 时，Chao 的高频相噪仍会与滤波窗口重叠。两种现象都影响扫频曲线的形状。

当 $f_R$ 远高于相噪测量带时，固定脉冲内的相位近似常值。此时 $\mathcal C_\alpha(0)=\sin\alpha$，$\mathcal D_\alpha(0)=1-\cos\alpha$。对 $\pi$ 旋转，计算基态的常值响应消失，且 $\mathcal C_\pi(u)=-2iu+O(u^2)$，所以基态二阶误差趋近 $f_R^{-2}\int f^2 S_\phi^{(1)}(f)\,\mathrm df$。Haar 指标仍包含旋转轴偏差，对 $\pi$ 保留 $2\sigma_\phi^2/3$ 的弱噪极限。$\pi/2$ 的基态输出为固定相位的叠加态，两种指标都保留有限的常值相位响应。

GTRI 代理谱的显著频噪峰在约 240 kHz。对 $\pi$ 旋转，$K_z$ 在 $u\simeq1.37$ 最大，$K_{\rm Haar}$ 在 $u=1$ 最大，因此基态误差峰出现在更低的 Rabi 频率。对原谱用细网格积分，两个最大值分别在约 172 kHz 和 243 kHz。拟合谱的对应位置是约 162 kHz 和 229 kHz，反映了峰形和谱权重的变化。Oxford 的 $\pi$ 基态原谱滤波误差在整个区间内由 $4.48\times10^{-5}$ 降到 $4.62\times10^{-8}$，拟合谱约 20 kHz 处的局部峰来自拟合谱重分配的权重。对 $\pi/2$，时间反演 $\tau\mapsto\pi/2-\tau$ 将余弦与正弦互换，所以 $\lvert\mathcal C_{\pi/2}\rvert=\lvert\mathcal D_{\pi/2}\rvert$。弱噪滤波给出 $\epsilon_{\rm Haar}=\tfrac43\epsilon_z$，两种指标在快驱动端均趋近平台。

在慢驱动端，729 代理的较强相噪在脉冲内快速摆动。对近高斯的零均值相位，$\mathbb E[e^{i\phi}]\simeq e^{-\sigma_\phi^2/2}$，使固定标称 Rabi 频率的相干旋转角缩小。令 $\delta\alpha=\alpha(e^{-\sigma_\phi^2/2}-1)$，在计算基态上的面积误差为 $\sin^2(\delta\alpha/2)\simeq(\alpha\sigma_\phi^2/4)^2$。对 10 kHz 的 GTRI $\pi$ 脉冲，这个四阶项约为 $1.08\times10^{-3}$，二阶原谱滤波为 $6.47\times10^{-5}$，而全相位传播得到 $1.15\times10^{-3}$。重标定实验脉冲面积会改变这项贡献。本扫频固定无噪声工作点的脉冲面积定义。

Chao FB+FF 的图示带内相位方差约为 $6.02\times10^{-3}\,\mathrm{rad}^2$。大部分方差在远低于 $10\,\mathrm{MHz}$ 的频段，因而在扫描右端，$\pi/2$ 基态、$\pi/2$ Haar 和 $\pi$ Haar 的原谱滤波分别接近 $\sigma_\phi^2/4$、$\sigma_\phi^2/3$ 和 $2\sigma_\phi^2/3$。$\pi$ 基态对这些慢分量的准静态响应为零，余下的约 $6.8\times10^{-6}$ 则来自有限频率响应。跨谱比较时，反映准静态轴向误差的曲线取决于带内相位方差，而 $\pi$ 基态还能反映高频尾部。
"""),
        code("""phase_scan = scan.compute_result() if RECOMPUTE else scan.load_result()
settings = phase_scan['settings']
print(f"{settings['n_rabi']} Rabi points, {settings['n_mc']} MC trajectories per point")
print('Maximum production replay difference:',
      max(check['production_max_absolute_error_difference'] for check in phase_scan['checks']))
print('Maximum relative change on halving the integration step:',
      max(max(check['half_step_relative_mean_change']) for check in phase_scan['checks']))
methods = (
    ('raw_filter', 'Measured PSD filter', '-', 1.9),
    ('fit', 'Fitted PSD filter', (0, (7, 3)), 1.55),
    ('MC', 'Ion Monte Carlo', (0, (1, 2)), 1.35),
)
sources = (
    ('Oxford', 'Oxford / Alice lock', '#006AA6', 'o'),
    ('GTRI', 'GTRI / 729 lock proxy', '#45454F', 's'),
    (scan.CHAO_SOURCE_ID, 'GTRI / Chao FB+FF', '#C44716', '^'),
    (scan.HIFI_SOURCE_ID, 'GTRI / hifi 729 lock', hifi_styles['lock'][0], 'D'),
)
source_handles = [
    Line2D([], [], color=color, marker=marker, markerfacecolor='white',
           markersize=5.2, lw=1.6, label=label)
    for _, label, color, marker in sources
]
method_handles = [
    Line2D([], [], color='#323232', ls=style, lw=width, label=label,
           marker='o' if method == 'MC' else None, markerfacecolor='white', markersize=4.5)
    for method, label, style, width in methods
]
legend_handles = source_handles + method_handles
for metric, title in (
    ('z', 'Basis-state infidelity'),
    ('haar', 'Haar-average gate infidelity'),
):
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.2), sharey=True, layout='constrained')
    fig.suptitle(title + ' from locked phase noise')
    for ax, angle, pulse_title in zip(axes, (.5, 1.), (r'$\\pi/2$ rotation', r'$\\pi$ rotation')):
        for source_index, (source_id, _, color, marker) in enumerate(sources):
            series = sorted(
                (row for row in phase_scan['rows']
                 if row['source_id'] == source_id and np.isclose(row['angle_over_pi'], angle)),
                key=lambda row: row['rabi_Hz'],
            )
            rabi_kHz = [row['rabi_Hz'] / 1e3 for row in series]
            for method, _, style, width in methods:
                is_mc = method == 'MC'
                ax.plot(rabi_kHz, [row[f'{metric}_{method}'] for row in series],
                        color=color, linestyle=style, lw=width,
                        marker=marker if is_mc else None, markerfacecolor='white',
                        markersize=4.5, markevery=(2*source_index, 8),
                        zorder=4 if is_mc else 3)
        ax.set(xscale='log', yscale='log', xlim=(10, 10_000), title=pulse_title,
               xlabel=r'Rabi frequency $\\Omega/(2\\pi)$ (kHz)')
        ax.grid(which='both', alpha=.17)
    axes[0].set_ylabel('1 − F')
    fig.legend(handles=legend_handles, loc='outside lower center', ncol=4, fontsize=9,
               handlelength=2.8, columnspacing=2.3)
    plt.show()
"""),
        md(r"""## 参考系端点与强噪声检查

### 与双比特序列的单比特模型核对

实测谱单门计算加载两份生产模型的配置，由各自的双比特时序取得脉冲转角和命令轴。对单门，调用生产代码的单比特传播入口并取第一离子的局部酉矩阵。对双比特时序，每个 SQ 段由同一个局部传播函数构造两个离子的酉矩阵，再以 $U_1\otimes U_2$ 作用于自旋态。固定离子参考系中，Oxford 和 GTRI 都用 $\chi_{\rm cmd}-\phi(t)$ 作为有效旋转轴角。Oxford 的 $\phi$ 是 Raman 两臂差相位，以 Alice 谱为输入，同源 RIN 下耦合乘子为 $1+r(t)$。GTRI 的 $\phi$ 是 729 nm 的单光学相位，以 tr_dat 谱为输入，单场 RIN 乘子为 $\sqrt{1+r(t)}$。[SQ 实测谱传播](measured_sq_noise.py) · [Oxford 生产传播](../oxford/gate_dynamics.py) · [GTRI 生产传播](../GTRI/gate_dynamics.py)

双比特计算按 SQ 驱动累计开启时间生成噪声记录，保留同源噪声在序列各段之间的相关性。此处孤立单门计算每次只传播一个脉冲。GTRI 主双比特计算采用 393 RIN 代理，这对应实测谱表中的 393 谱行。两份 729 RIN 数据用于额外的孤立脉冲对照。

取 $K=1,6$ 的双比特时序，在 Rabi 标定误差为零时，分别注入相噪、幅噪及两者。将实际 SQ 段的噪声记录原样送回孤立单门，每种方案比较 48 个局部传播矩阵，矩阵元完全一致。独立按中点哈密顿量连乘矩阵指数复核，Oxford 和 GTRI 的最大矩阵元差分别为 $1.89\times10^{-15}$ 和 $1.78\times10^{-15}$。

### 端点检查

取 $W(t)=\exp[i\phi(t) Z/2]$。随相位系的哈密顿量含 $\dot\phi Z/2$，返回固定离子系需要 $U_{\rm fix}=W(T)U_{\rm fol}W^\dagger(0)$。$\pi$ 和 $2\pi$ 的计算态布居不受端点旋转改变，$\pi/2$ 的目标是叠加态，因此需要端点。以下用独立 ODE 和生产传播器验证这个等式。

实际 729 锁定代理在约 240 kHz 有显著相噪，其 $\pi$ 转动的全非线性误差高于二阶核预测。降低同一谱的幅度后，Monte Carlo 与二阶预测之比回到接近 1。时步从 20 ns 减为 10 ns 后，全强度结果的变化小于统计标准误。Oxford 的 SQ 线偏振在共同光学分母下单束差分 Stark 系数为零，有限分母残余单独列作敏感度诊断。式 (135) 的阶梯倾轴机制因此没有并入当前 Oxford 模型。
"""),
        code("""for name in ('reference_frame_check','GTRI_729_locked_pi_phase_strength_check','Oxford_SQ_Stark_audit'):
    print(name)
    rows = measured_result[name]
    show_rows(rows, list(rows[0]))
"""),
    ])
    notebook = nbformat.v4.new_notebook(cells=cells, metadata={
        'kernelspec':{'name':'qutip_new','display_name':'Python (qutip_new)','language':'python'},
        'language_info':{'name':'python','version':'3.11'},
    })
    nbformat.write(notebook, NOTEBOOK)
    return notebook


def execute(notebook):
    if Path(sys.executable).resolve()!=PYTHON.resolve():
        raise RuntimeError('Run with the existing qutip_new interpreter')
    work = HERE/'_work'
    spec = work/'jupyter/kernels/jiang-sq-local'
    spec.mkdir(parents=True,exist_ok=True)
    base = PYTHON.parent
    environment = {
        'PATH':os.pathsep.join(map(str,(base,base/'Library/bin',base/'Scripts',os.environ['PATH']))),
        'IPYTHONDIR':str(work/'ipython'),
        'JUPYTER_RUNTIME_DIR':str(work/'jupyter_runtime'),
        'PYTHONIOENCODING':'utf-8',
        'OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OMP_NUM_THREADS':'1',
    }
    (spec/'kernel.json').write_text(json.dumps({
        'argv':[str(PYTHON),'-m','ipykernel_launcher','-f','{connection_file}'],
        'display_name':'Existing qutip_new','language':'python','env':environment,
    }),encoding='utf8')
    os.environ['JUPYTER_PATH'] = str(work/'jupyter')+os.pathsep+os.environ.get('JUPYTER_PATH','')
    os.environ.update(environment)
    client = NotebookClient(
        notebook,timeout=1800,kernel_name='jiang-sq-local',
        resources={'metadata':{'path':str(HERE)}},
    )
    client.execute()
    nbformat.write(notebook,NOTEBOOK)
    code = [cell for cell in notebook.cells if cell.cell_type=='code']
    report = {
        'notebook_sha256':hashlib.sha256(NOTEBOOK.read_bytes()).hexdigest(),
        'interpreter':sys.executable,
        'executed_code_cells':sum(cell.execution_count is not None for cell in code),
        'inline_figures':sum('image/png' in output.get('data',{})
                             for cell in code for output in cell.outputs),
        'errors':[output.ename for cell in code for output in cell.outputs
                  if output.output_type=='error'],
    }
    assert report['executed_code_cells']==len(code) and not report['errors']
    (HERE/'notebook_execution.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    args = parser.parse_args()
    notebook = build()
    if args.execute:
        execute(notebook)
