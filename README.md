# 右腕红钮微调归档

`original/` 保存 2026-12-11 从 Orin 取回的微调代码、随附标定和使用说明。`full-frame/` 使用相同的识别、微调和录像代码，并提供独立入口 `run_full_frame.sh`。代码备份包含程序需要的 HTML 模板。

全图版已独立部署到 Orin 的 `~/right_wrist_align_fullframe`。入口固定使用完整右腕画面，等价于 `--roi-frac 0 0 1 1`。它会加载本机 ROS 环境和 NativeArm SDK，预设单步上限 2 mm、像素阈值 2 px。通过 `ROBOT_ENV_FILE` 和 `NATIVE_ARM_SDK` 可以指定其它设备的对应路径。

```bash
bash ~/right_wrist_align_fullframe/run_full_frame.sh --gap-mm 65
```

`65` 是本次预览沿用的间隙。按钮或夹爪位置有变化时，填入实测的指尖沿工具轴到帽面的间隙（mm）。预览图和回放保存在全图版目录。复核红圈落在帽面并确认现场后，可以在同一条命令末尾加 `--execute` 开始横移对准。

整帧同时参与颜色筛选。画面中出现面积接近的其它红色物体时，原识别器会报告歧义并停止。全图版已在 640×480 实机右腕画面做过预览，红圈命中按钮，未执行横移。
