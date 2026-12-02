# 交替键长 $\mathrm{H}_8$ 重整化密度矩阵下折叠（RDMD）：源数据与代码
# Renormalized Density Matrix Downfolding of Dimerized $\mathrm{H}_8$ Chains: Source Data and Code

2026 秋《凝聚态物理》课程论文源数据与分析代码仓库。本文在 Chang–Joshi–Wagner [[Phys. Rev. B **110**, 195103 (2024)](https://doi.org/10.1103/PhysRevB.110.195103)] 等间距 $\mathrm{H}_8$ 链重整化密度矩阵下折叠（RDMD）的基础上，将体系推广至长短键交替的二聚化开链，系统研究全电子边缘自旋现象、多层次有效模型下折叠以及不同电子结构方法精度阶梯下的稳健性。

Companion repository for our Fall 2026 *Condensed Matter Physics* term paper. Extending renormalized density matrix downfolding (RDMD) [Y. Chang, S. Joshi, and L. K. Wagner, [Phys. Rev. B **110**, 195103 (2024)](https://doi.org/10.1103/PhysRevB.110.195103)] from uniform to bond-alternating linear $\mathrm{H}_8$ chains, this repository archives the processed source datasets, reproducible analysis scripts, and publication figures.

---

## 作者 / Authors

Botao Hu, Yuchen Li, and Yuanqing Yang (listed alphabetically by surname)  
Department of Physics, Fudan University, Shanghai 200433, China

---

## 目录结构 / Repository Layout

- `data/all_electron/` — 全电子 400SA-CASSCF(8,8) 多体基准数据（几何扫描描述符、正交 IAO 积分、逐站磁化与局域自旋激发谱） / Pre-fitting all-electron 400SA-CASSCF(8,8) benchmarks (geometry-scan descriptors, orthogonal IAO integrals, site magnetizations, and local spin spectral functions).
- `data/downfolding/` — 有效模型下折叠结果（线性 DMD 与态配对 R-DMD、双 $J$ 交替海森堡与四参数扩展 Hubbard–SSH、光吸收谱及垂直电离阈对照） / Effective-model downfolding datasets (linear DMD vs. paired R-DMD, dual-$J$ alternating Heisenberg vs. four-parameter extended Hubbard–SSH, optical absorption spectra, and vertical ionization boundary).
- `data/methods_hierarchy/` — 电子结构方法精度阶梯对照数据（ROHF/HS-UHF/BS-UHF、SC-NEVPT2 动态关联与实空间共用 Jastrow VMC） / Electronic-structure hierarchy benchmarks (ROHF/HS-UHF/BS-UHF, SC-NEVPT2 dynamic correlation, and real-space shared-Jastrow VMC).
- `scripts/` — 可复现数据分析与制图脚本 / Reproducible analysis and figure-generation scripts.
- `figures/` — 论文正式图件 / Publication figures.
