# MNIST 对抗样本生成与对抗训练实验

本项目基于 PyTorch 实现 MNIST 分类模型的对抗攻击与对抗训练，支持 FGSM/PGD 两种主流攻击算法，可用于验证深度学习模型的鲁棒性。

## 目录结构

./  
├── main.py # 入口文件  
├── solver.py # 训练、攻击核心逻辑  
├── adversary.py  
├── cleaner.py  
├── checkpoints/ # 模型权重（可自创env_name目录）  
├── output/ # 对抗样本对比图  
├── utils/ # 工具函数  
└── models/ # 模型定义

## 使用方法

1. 训练基础模型

```bash
   python main.py --mode train --env_name [NAME]
```

2. 生成对抗样本（非定向）

```bash
   python main.py --mode generate --attack_type PGD/FGSM --epsilon 0.05 --iteration 15 --env_name [NAME] --load_ckpt best_acc.tar
```

3. 定向对抗攻击

```bash
   python main.py --mode generate --attack_type PGD/FGSM--epsilon 0.05 --target 3 --env_name [NAME] --load_ckpt best_acc.tar
```

4. 对抗训练（提升鲁棒性）

```bash
   python main.py --mode adv_train --attack_type PGD/FGSM --epsilon 0.05 --iteration 15 --env_name [NAME]
```

## 对抗训练核心步骤

1.  训练基础 MNIST 分类模型；
2.  加载模型，用 PGD 生成对抗样本；
3.  将原图与对抗样本拼接，进行联合训练；
4.  测试模型在干净样本与对抗样本上的表现。

- 支持攻击类型：FGSM、PGD
- 支持非定向/定向攻击（`--target` 指定目标类别）
- 自动保存最优模型与可视化结果
