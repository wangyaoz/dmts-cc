"""
散射模型（Dispersion Model）实现
论文章节：Section 2 - Dispersion Model for Spectral Variability
生成变异端元 M_var
"""

import torch
import torch.nn as nn
import numpy as np

class DispersionModel(nn.Module):
    """
    散射模型，基于质量弹簧方程和物理参数生成光谱变异
    论文公式 (1)-(5)
    """
    
    def __init__(self, n_bands=198, n_endmembers=4, K=3):
        """
        Args:
            n_bands: 波段数 L=198
            n_endmembers: 端元数 P=4
            K: 质量弹簧方程数（论文1-184: K=3）
        """
        super(DispersionModel, self).__init__()
        
        self.n_bands = n_bands
        self.n_endmembers = n_endmembers
        self.K = K
        
        # 波长范围 380-2500 nm (AVIRIS)
        # 注册为buffer，这样会自动跟随模型移动到正确的设备
        self.register_buffer('wavelengths', torch.linspace(380, 2500, n_bands))
        
        # 可学习的散射参数 Λ=[ρ, ω0, γ, εr]
        # ρ: 粒子密度，收紧到 [0.001, 1.0]，初始化在中央避免边界梯度截断
        self.rho = nn.Parameter(torch.rand(n_endmembers, K) * 0.5 + 0.1)

        # ω0: 共振频率，按 Jasper Ridge 4 端元的物理吸收峰锚定
        # 顺序: [Tree(植被), Water(水体), Soil(土壤), Road(道路)]
        # K=3 个振子各对应主要吸收特征
        omega0_prior = torch.tensor([
            [680.0,  970.0, 1450.0],   # Tree: 叶绿素红边 / 叶片水 / 液态水
            [760.0, 1450.0, 1940.0],   # Water: 水的三个主吸收带
            [900.0, 1200.0, 2200.0],   # Soil: 铁氧化物 / 组合 / Al-OH 黏土
            [500.0, 1200.0, 2100.0],   # Road: 人工材料宽频特征
        ])  # (P, K)
        # 在先验锚点 ±80 nm 内加小扰动，之后允许网络自由学习
        omega0_init = omega0_prior + torch.randn(n_endmembers, K) * 80.0
        omega0_init = omega0_init.clamp(380, 2500)
        self.omega0 = nn.Parameter(omega0_init)

        # γ: 阻尼系数，收紧到 [0.001, 0.5]，过大的 γ 会使 χ 失去特征
        self.gamma = nn.Parameter(torch.rand(n_endmembers, K) * 0.3 + 0.05)

        # εr: 相对介电常数 [1, 8]
        self.epsilon_r = nn.Parameter(torch.rand(n_endmembers) * 3 + 1.5)
        
    def clamp_parameters(self):
        """约束参数在物理有效范围内（收紧 ρ/γ 上界，避免过阻尼使 χ 特征消失）"""
        with torch.no_grad():
            self.rho.clamp_(0.001, 1.0)
            self.omega0.clamp_(380, 2500)
            self.gamma.clamp_(0.001, 0.5)
            self.epsilon_r.clamp_(1, 8)
    
    def compute_susceptibility(self, rho=None, omega0=None, gamma=None):
        """
        计算电磁感应率 χ(ω)
        论文公式 (1)-(2)
        可接受外部传入参数（用于 EE 网络驱动散射模型）
        """
        if rho is None:   rho   = self.rho
        if omega0 is None: omega0 = self.omega0
        if gamma is None:  gamma  = self.gamma

        omega  = self.wavelengths.unsqueeze(0).unsqueeze(0)  # (1, 1, L)
        omega0 = omega0.unsqueeze(-1)  # (P, K, 1)
        rho    = rho.unsqueeze(-1)     # (P, K, 1)
        gamma  = gamma.unsqueeze(-1)   # (P, K, 1)

        denominator = (omega0**2 - omega**2)**2 + (gamma * omega)**2
        chi_real = rho * (omega0**2 - omega**2) / (denominator + 1e-8)
        chi_imag = rho * (gamma * omega)         / (denominator + 1e-8)

        chi_real = chi_real.sum(dim=1)  # (P, L)
        chi_imag = chi_imag.sum(dim=1)  # (P, L)

        return chi_real, chi_imag

    def compute_refractive_index(self, chi_real, epsilon_r=None):
        """
        计算折射率 n(ω)
        论文公式 (3): n = sqrt(εr + χ_real)
        """
        if epsilon_r is None:
            epsilon_r = self.epsilon_r
        epsilon_r = epsilon_r.unsqueeze(-1)  # (P, 1)
        n = torch.sqrt(epsilon_r + chi_real + 1e-8)
        return n
    
    def compute_reflectance(self, n, chi_imag):
        """
        计算反射率 R(ω)
        论文公式 (4)-(5): Fresnel方程 + 吸收
        """
        # Fresnel反射系数（垂直入射）
        R_fresnel = ((n - 1)**2) / ((n + 1)**2 + 1e-8)
        
        # 吸收系数（基于虚部）
        absorption = torch.exp(-torch.abs(chi_imag))
        
        # 最终反射率
        R = R_fresnel * absorption
        
        return R
    
    def forward(self, M_vca, delta_params=None):
        """
        生成变异端元
        Args:
            M_vca: (L×P) VCA提取的初始端元
            delta_params: 可选 (d_rho, d_omega0, d_gamma, d_eps) 由 EE 网络输出的参数偏移
        Returns:
            M_var: (L×P) 变异端元（反射率乘子，乘以 M_vca）
        """
        self.clamp_parameters()

        if delta_params is not None:
            d_rho, d_omega0, d_gamma, d_eps = delta_params
            rho       = (self.rho       + d_rho  ).clamp(0.001, 3)
            omega0    = (self.omega0    + d_omega0).clamp(380, 2500)
            gamma     = (self.gamma     + d_gamma ).clamp(0.001, 3)
            epsilon_r = (self.epsilon_r + d_eps   ).clamp(1, 8)
        else:
            rho, omega0, gamma, epsilon_r = self.rho, self.omega0, self.gamma, self.epsilon_r

        # 计算散射特性
        chi_real, chi_imag = self.compute_susceptibility(rho, omega0, gamma)
        n = self.compute_refractive_index(chi_real, epsilon_r)
        R = self.compute_reflectance(n, chi_imag)
        
        # 限制反射率在合理范围内 [0, 1]
        R = torch.clamp(R, 0.0, 1.0)
        
        # 应用散射变化到初始端元
        # M_var = M_vca ⊙ R^T
        # 确保M_vca在正确的设备上
        if isinstance(M_vca, torch.Tensor):
            M_vca_torch = M_vca.to(self.wavelengths.device)
        else:
            M_vca_torch = torch.from_numpy(M_vca).float().to(self.wavelengths.device)
        
        # 不在此处 clamp，由 dmts_net 在 M_hat 层统一限幅
        M_var = M_vca_torch * R.T  # (L×P)

        return M_var


if __name__ == "__main__":
    # 测试散射模型
    from data_preprocess import JasperRidgePreprocessor
    from vca import VCA
    
    # 加载数据
    preprocessor = JasperRidgePreprocessor()
    hsi_2d, _, _ = preprocessor.load_and_preprocess()
    
    # 提取初始端元
    vca = VCA(n_endmembers=4)
    M_vca = vca.fit(hsi_2d.T)
    
    # 应用散射模型
    dm = DispersionModel(n_bands=198, n_endmembers=4, K=3)
    M_var = dm(torch.from_numpy(M_vca).float())
    
    print(f"M_vca shape: {M_vca.shape}")
    print(f"M_var shape: {M_var.shape}")
    print(f"M_var range: [{M_var.min():.4f}, {M_var.max():.4f}]")
