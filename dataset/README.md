# Dataset preparation / 数据准备
Place the original feature files here (or pass `--features-root`). 数据文件需自行获取，仓库不分发数据。

| Dataset | Filename | MATLAB keys |
|---|---|---|
| Scene15 | scene15_mtv.mat | X, gt |
| Animal | animal.mat | X, Y or gt |
| LandUse_21 | LandUse_21.mat | X, Y or gt |
| Caltech101_20 | Caltech101-20.mat | X, Y or gt |

`X` is a MATLAB cell row containing per-view feature matrices. Labels are integer class IDs (zero-based or one-based). Use the same feature versions as the original experiments; exact download URLs and checksums were not supplied. 原始特征版本及校验值尚未提供，不应任意替换为其他特征版本。
