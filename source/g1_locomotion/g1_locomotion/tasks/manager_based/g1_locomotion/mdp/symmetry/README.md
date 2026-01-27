# G1 29DOF 对称性增强功能使用说明

本文件实现了G1人形机器人（29DOF版本）的对称性增强功能，用于PPO强化学习算法。

## 功能特点

1. **左右对称增强**: 对观测值和动作进行左右镜像变换
2. **关节映射**: 正确处理G1机器人的29个关节的左右对称关系
3. **观测空间变换**: 包括速度、重力投影、高度扫描等观测数据的对称变换
4. **动作空间变换**: 对关节动作进行对称映射和符号调整

## 关节映射规则

### G1 29DOF 关节索引：
- 左腿：[0-5] (hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll)
- 右腿：[6-11] (hip_pitch, hip_roll, hip_yaw, knee, ankle_pitch, ankle_roll)
- 腰部：[12-14] (waist_yaw, waist_roll, waist_pitch)
- 左臂：[15-21] (shoulder_pitch/roll/yaw, elbow, wrist_roll/pitch/yaw)
- 右臂：[22-28] (shoulder_pitch/roll/yaw, elbow, wrist_roll/pitch/yaw)

### 对称变换规则：
- **位置交换**: 左侧关节 ↔ 右侧关节
- **符号翻转**: roll和yaw关节需要翻转符号以保持物理一致性
- **腰部处理**: waist_yaw和waist_roll翻转符号，waist_pitch保持不变

## 使用方法

### 在训练配置中启用：

```python
from rsl_rl.algorithms.ppo_cfg import PPOCfg
import g1_locomotion.tasks.manager_based.g1_locomotion.mdp.symmetry.g1_29dof as g1_symmetry

# 配置对称性增强
symmetry_cfg = {
    "use_data_augmentation": True,  # 启用数据增强
    "use_mirror_loss": False,       # 可选：启用镜像损失
    "data_augmentation_func": g1_symmetry.compute_symmetric_states,
    "mirror_loss_coeff": 0.1        # 镜像损失权重（如果启用）
}

# 在PPO配置中添加
ppo_cfg = PPOCfg(
    # ... 其他配置
    symmetry_cfg=symmetry_cfg
)
```

### 效果说明：

1. **数据效率**: 通过左右对称变换，训练数据量增加一倍
2. **泛化能力**: 学习到的策略对左右方向运动更加鲁棒
3. **对称性约束**: 可通过镜像损失强制策略学习对称行为

## 文件结构

- `compute_symmetric_states()`: 主要的对称变换函数
- `_transform_policy_obs_left_right()`: 观测值的左右对称变换
- `_transform_actions_left_right()`: 动作的左右对称变换
- `_switch_g1_joints_left_right()`: G1关节数据的左右对称映射

## 注意事项

1. 此实现专门针对G1 29DOF机器人设计
2. 观测空间的索引基于特定的观测组合，如需修改观测项需要相应调整
3. 函数已处理tuple输入以兼容不同的调用方式
4. 高度扫描数据假设为11x17网格模式