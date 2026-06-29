# LeRobot 检查与通用转换工具

`inspect_lerobot.py` 是通用只读 inspector；`convert_lerobot.py` 用于所有满足下述输入契约的
数据集。检查和转换入口彼此独立。

## 只读检查

```bash
cd EventVLA

python tools/lerobot_conversion/inspect_lerobot.py \
  --dataset /path/to/source_lerobot \
  --output /tmp/lerobot_inspect.json
```

不指定 `--output` 时，JSON 报告直接输出到终端：

```bash
python tools/lerobot_conversion/inspect_lerobot.py \
  --dataset /path/to/source_lerobot
```

大多数情况下默认抽查 3 个 Parquet 已经够用。也可以增加抽查数量：

```bash
python tools/lerobot_conversion/inspect_lerobot.py \
  --dataset /path/to/source_lerobot \
  --sample-parquets 10 \
  --output /tmp/lerobot_inspect.json
```

## 报告包含什么

- `info.json`、`modality.json` 的现有内容；
- LeRobot v2/v3 版本线索；
- task/episode 元数据的格式、字段和少量样例；
- 数据 Parquet 的文件数量、列名、Arrow 类型；
- 每列单帧元素的 shape、dtype、代表值；
- 前 64 行中观察到的元素 shape，用于发现变长向量；
- 视频数量、扩展名、路径样例、相机 feature 和路径模板；
- 必要元数据文件是否存在。

检查过程对数据集完全只读。只有显式传入 `--output` 时，才会在指定位置写一份报告文件。
为保证这个约束，程序不允许把 `--output` 放在被检查的数据集目录内部。

## 下一步

把生成的 `lerobot_inspect.json` 发回来。新的转换器将根据报告确定：

- state/action 的源列、维度、顺序和语义；
- episode、task、timestamp 的组织方式；
- 相机键和视频是 episode 级还是合并文件；
- LeRobot 版本及需要保留或重建的元数据；
- 关键帧标注是否存在、存放在哪里。

## 通用转换

输入数据必须满足：LeRobot v2.x、每个 episode 一个 Parquet、20 维 observation/action
采用当前双臂笛卡尔增量布局、腕部图像以 JPEG bytes 嵌入 Parquet。转换器保留原始 20 维
observation/action，不做关节空间转换，并执行以下结构转换：

- `observation.images.camera0` 的嵌入 JPEG → 左腕 MP4；
- `observation.images.camera1` 的嵌入 JPEG → 右腕 MP4；
- 不输出四路触觉图像；
- `actions` 改为目标 Parquet 中的 `action`，数值和顺序不变；
- 保留已有 `keyframe_steps`，没有标注时写入 `[]`；
- 生成 `modality.json`、`stats_gr00t.json` 和 EventVLA v2 元数据。

默认源列为 `observation.state`、自动检测 `actions`/`action`、左右腕相机分别为
`observation.images.camera0` 和 `observation.images.camera1`。先转换一个 episode：

```bash
uv run --with numpy --with pyarrow \
  python tools/lerobot_conversion/convert_lerobot.py \
  --source /path/to/source_dataset \
  --output /tmp/converted_test \
  --max-episodes 1
```

程序会依次从 PATH、当前 Python 环境和 Conda 根目录自动查找 ffmpeg。也可以显式传入：

```bash
--ffmpeg /home/rvsa/miniconda3/bin/ffmpeg
```

全量转换：

```bash
uv run --with numpy --with pyarrow \
  python tools/lerobot_conversion/convert_lerobot.py \
  --source /path/to/source_dataset \
  --output /path/to/data_root/dataset_name
```

源列名不同时可显式覆盖：

```bash
python tools/lerobot_conversion/convert_lerobot.py \
  --source /path/to/source_dataset \
  --output /path/to/data_root/dataset_name \
  --state-key observation.state \
  --action-key actions \
  --left-camera observation.images.camera0 \
  --right-camera observation.images.camera1
```

训练配置使用：

```yaml
datasets:
  vla_data:
    data_root_dir: /path/to/data_root
    data_mix: your_dataset_mix
    action_mode: abs  # 表示直接使用已存储的混合 delta-pose/absolute-gripper action

framework:
  action_model:
    action_dim: 20
    state_dim: 20
    action_horizon: 50
    future_action_window_size: 49
```

对应 `robot_type` 已注册为 `bimanual_cartesian_delta_20d`，默认 action horizon 为 50。每个
具体数据集仍需在 `mixtures.py` 中加入 `(dataset_name, weight,
"bimanual_cartesian_delta_20d")`。转换器会保留已有 `keyframe_steps`；没有标注时写入空列表，
此时训练应关闭 keyframe/event teacher target 和 keyframe memory。
