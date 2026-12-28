# BCE 双塔中药处方推荐
使用 Python 3.11、NumPy 1.26.4 与 PyTorch 2.7.1。将课程数据包的 data 和 features 目录放在项目根目录，保留 optimized_result 下的固定划分。仅使用课程数据。

1. python dual_v3.py 训练 V3 分支，生成双种子全量权重及 validation_attention64_rank.pt。
2. python second_seed.py 补齐 V3 的第二份本地对照权重。
3. python dual_refined.py 训练 BCE 分支，按加权验证 F1@5 选择轮次。已有权重时直接读取。
4. python evaluate.py 计算各分支及融合结果，输出 result/submission.csv。按原始实验配置进行训练时，权重和预测可能因设备及软件版本有细微差别。

本地复核使用已保存的检查点。代码包包含训练脚本和划分文件，数据及权重由使用者自行准备。原始提交的 SHA256 为 30b6752aebe01aac44958b1a872d219d161233b53c0c29435c597454dc1937c9。
