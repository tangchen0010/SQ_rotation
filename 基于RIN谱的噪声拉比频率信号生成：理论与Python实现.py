# # 基于RIN谱的噪声拉比频率信号生成：理论与Python实现

# ## 1. 问题描述

# 已知一束光的平均拉比频率 \(\Omega_0\) (Hz) 以及相对强度噪声（RIN）功率谱密度（单位为 dBc/Hz 或 1/Hz），需要生成一段给定时长 \(T\)、采样率 \(f_s\) 的时域噪声拉比频率信号 \(\Omega(t)\)。

# ---

# ## 2. 理论基础

# ### 2.1 拉比频率与光强的依赖关系

# 拉比频率 \(\Omega(t)\) 与光电场幅度成正比，从而与光强的平方根成正比：

# \[
# \Omega(t) = \Omega_0 \sqrt{1 + \frac{\delta P(t)}{P_0}}
# \]

# 其中 \(P_0\) 是平均光功率，\(\delta P(t)\) 是功率波动。对于小噪声情形 \(\left|\delta P/P_0\right|\ll 1\)，可线性化：

# \[
# \Omega(t) \approx \Omega_0 \left(1 + \frac{1}{2} \frac{\delta P(t)}{P_0}\right)
# \]

# 定义相对强度波动：

# \[
# r(t) = \frac{\delta P(t)}{P_0}
# \]

# 其功率谱密度（单边带）即为 **RIN** 谱 \(S_{\text{RIN}}(f)\)（单位：1/Hz 或 dBc/Hz）。

# ### 2.2 拉比频率噪声的功率谱密度

# 由线性关系：

# \[
# \delta\Omega(t) = \Omega(t) - \Omega_0 \approx \frac{\Omega_0}{2} \, r(t)
# \]

# 因此 \(\delta\Omega(t)\) 的单边带功率谱密度为：

# \[
# \boxed{S_{\delta\Omega}(f) = \left(\frac{\Omega_0}{2}\right)^2 S_{\text{RIN}}(f) = \frac{\Omega_0^2}{4} S_{\text{RIN}}(f)}
# \]

# 若 RIN 谱以 **dBc/Hz** 给出，需先转换为线性值：

# \[
# S_{\text{RIN}}^{\text{lin}}(f) = 10^{\,S_{\text{RIN}}^{\text{dB}}(f)/10}
# \]

# ### 2.3 生成具有指定 PSD 的随机时间序列（频域法）

# 设总时长 \(T\)，采样率 \(f_s\)，采样点数 \(N = f_s T\)（建议为 2 的幂以加速 FFT）。频率分辨率 \(\Delta f = f_s / N\)。采用 **频域法** 生成实随机信号：

# 1. **构造双边带 PSD**：令 \(S_{\text{double}}(f) = \frac{1}{2} S_{\delta\Omega}(|f|)\) 对于 \(f \neq 0\)，且 \(S_{\text{double}}(0)=0\)。
# 2. **生成复数频谱** \(X[k]\)（\(k=0,\dots,N-1\)，对应频率 \(f_k = k f_s/N\)）：
#    \[
#    \mathbb{E}\left[|X[k]|^2\right] = N f_s \, S_{\text{double}}(f_k)
#    \]
#    - 对 \(k=1,2,\dots,\lfloor (N-1)/2 \rfloor\) 的正频率分量：幅度 \(\sqrt{N f_s S_{\text{double}}(f_k)}\)，相位均匀分布在 \([0,2\pi)\)。
#    - 共轭对称填充负频率：\(X[N-k] = X[k]^*\)。
#    - 直流 \(X[0]=0\)，若 \(N\) 为偶数则奈奎斯特频率 \(X[N/2]=0\)。
# 3. **逆 FFT** 得到时域序列 \(x[n]\)，取实部即得 \(\delta\Omega(t)\)。
# 4. **最终信号**：\(\Omega(t) = \Omega_0 + \delta\Omega(t)\)。



## 3. Python 实现


import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d

def generate_rabi_noise(Omega0, rin_freq, rin_psd_dB, T, fs, seed=None):
    """
    根据 RIN 谱生成噪声拉比频率信号。

    参数
    ----------
    Omega0 : float
        平均拉比频率 (Hz)
    rin_freq : array_like
        RIN 谱的频率数组 (Hz)
    rin_psd_dB : array_like
        RIN 谱的功率谱密度 (dBc/Hz)
    T : float
        信号总时长 (秒)
    fs : float
        采样率 (Hz)
    seed : int, optional
        随机种子

    返回
    -------
    t : ndarray
        时间数组 (秒)
    Omega : ndarray
        拉比频率信号 (Hz)
    """
    if seed is not None:
        np.random.seed(seed)

    # 1. 将 RIN 从 dBc/Hz 转换为线性 (1/Hz)
    rin_psd_lin = 10 ** (np.array(rin_psd_dB) / 10.0)

    # 2. 插值到正频率网格
    N = int(fs * T)
    f_pos = np.fft.rfftfreq(N, d=1/fs)          # 正频率数组 (0, Δf, ..., fs/2)
    # 插值函数 (外推为 0)
    interp_func = interp1d(rin_freq, rin_psd_lin, kind='linear', 
                           bounds_error=False, fill_value=0.0)
    rin_psd_interp = interp_func(f_pos)

    # 3. 计算 δΩ 的单边带 PSD 和双边带 PSD
    S_deltaOmega_ss = (Omega0**2 / 4) * rin_psd_interp   # 单边带 (正频率)

    # 构造双边带 PSD 用于全频段 FFT
    f_all = np.fft.fftfreq(N, d=1/fs)
    S_double = np.zeros(N)
    # 更方便：直接对每个正频率 f>0 赋值 S_double[f] = S_deltaOmega_ss(f)/2
    for i, f in enumerate(f_all):
        if f > 0:
            idx = np.argmin(np.abs(f_pos - f))   # 找最近的正频率点
            S_double[i] = S_deltaOmega_ss[idx] / 2.0
        # f==0 已经为 0

    # 4. 生成复数频谱 X[k] 使得 E[|X|^2] = N * fs * S_double
    X = np.zeros(N, dtype=complex)
    # 直流和奈奎斯特点置零
    X[0] = 0.0
    if N % 2 == 0:
        X[N//2] = 0.0

    # 对每个正频率 (k = 1 到 floor((N-1)/2))
    k_pos = range(1, N//2) if N % 2 == 0 else range(1, (N+1)//2)
    for k in k_pos:
        S_val = S_double[k]   # 双边带 PSD 值
        amplitude = np.sqrt(N * fs * S_val)
        phase = 2.0 * np.pi * np.random.rand()
        X[k] = amplitude * np.exp(1j * phase)
        X[N-k] = np.conj(X[k])   # 共轭对称

    # 5. 逆 FFT 得到时域信号 (取实部)
    delta_Omega = np.fft.ifft(X).real

    # 6. 加上直流分量
    Omega = Omega0 + delta_Omega

    t = np.arange(N) / fs
    return t, Omega