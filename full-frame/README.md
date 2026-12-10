# 右腕红按钮连续微调与录像回放

日常运行入口是 `app/wrist_record.py`。它从当前右臂姿态开始，用腕部彩色相机识别红按钮，每次保持姿态横移一步，再拍图计算下一步。红圈是检测到的按钮中心，绿十字是指尖沿工具轴前进时在按钮帽面上的预计落点。两者的中心距离连续三次都在 2 像素以内时结束，并生成可离线播放的 HTML。

## 1. 将整个目录传到 Jetson

在 Windows PowerShell 运行一次。

```powershell
scp -r .\right_wrist_align jetson@192.168.127.100:~/jszn123/
```

## 2. 加载实机环境

右腕相机、MoveIt 和机械臂控制器沿用之前单步微调成功时的服务。在 Jetson 的新 Bash 终端执行以下命令。

```bash
cd ~/jszn123/right_wrist_align
WS="$HOME/em_robot/em_robot_moveit2"
source /opt/ros/humble/setup.bash
source "$WS/install/setup.bash"
export PYTHONPATH="$WS/src/moveit_native_python_sdk${PYTHONPATH:+:$PYTHONPATH}"
```


## 3. 测间隙，预览红圈和十字

按钮固定，按钮帽面应近似垂直于工具进给轴。测量**实际指尖沿工具轴到按钮帽面的间隙**，单位为毫米。输入当前值(实际由深度相机或者雷达测量)。下面的搜索框来自此前成功对齐的 640×480 腕图，覆盖了从按钮初始位置到绿十字的整段路径。

```bash
read -rp "当前指尖到按钮帽的轴向间隙 (mm)： " GAP_MM
args=(--gap-mm "$GAP_MM" --step-mm 2 --tol-px 2 --roi-frac 0.47 0.08 0.65 0.45)
/usr/bin/python3 app/wrist_record.py "${args[@]}"
```

这条命令只读腕图，会打印两个中心的像素坐标、中心距离和报告路径。在当前目录的 `wrist_auto_preview.png` 中确认红圈套住目标按钮，且搜索框能容下按钮移到绿十字位置后的整个圆面。按钮换位置后，可按原图宽高调整 `--roi-frac X0 Y0 X1 Y1` 中的四个比例。

## 4. 连续执行并保存报告

在刚才的同一个 Jetson 终端运行。旧项目里的参数数组如果含有 `--report ../right_handeye_report.json`，请先按第 3 步重建数组，让程序读取本包里的标定。

```bash
/usr/bin/python3 app/wrist_record.py "${args[@]}" --execute
```

每步最多横移 2 mm，接近中心时会缩小步长。终端显示 `重合确认 3/3` 和 `已对齐` 后结束横移，显示 `回放文件` 后 HTML 已写好。目标丢失、跳到另一红色物体或持续没有缩短误差时，程序会结束并说明原因。单次运行最多 100 步、累计横移指令最多 100 mm。程序只做对准，按压属于另一个动作。

需要只做连续调整、跳过录像时，使用同一组参数运行 `/usr/bin/python3 app/wrist_auto.py "${args[@]}" --execute`。

## 5. 看结果

从包根目录运行时，每次预览和执行都会在 `reports/` 下生成一个带时间戳的 HTML。终端会打印本次文件的完整路径。有桌面的 Jetson 可直接用浏览器打开。若要在 Windows 看，在 PowerShell 运行以下命令，将文件名替换为刚才打印的实际名称。

```powershell
$reportName = "wrist_填入本次时间戳.html"
scp "jetson@192.168.127.100:~/jszn123/right_wrist_align/reports/$reportName" .
Invoke-Item ".\$reportName"
```

在 HTML 里点击“逐步记录”中的观测行即可定位对应视频帧，再查看该步的像素误差和腕系位移。图像轨迹显示红圈在原图上的移动，腕系指令轨迹累计执行成功的横移量。有新鲜的 `body_link ← right_arm_link7` TF 时，“位置反馈”还会显示机身坐标系中的腕部运动。HTML 已内嵌视频，单独复制这一个报告就能回放。

## 参数和标定放在哪里

| 文件 | 用途 |
|---|---|
| `config/wrist.yaml` | 右腕图像与 CameraInfo 话题、光学系、工具轴和指尖位置。随包取项目默认双指中心 `[0, 0, 0.120]` m；使用单指或改装工具时填实际接触点在 `right_arm_link7` 下的坐标。 |
| `config/right_handeye_report.json` | 随包的右腕手眼报告，矩阵方向为 `right_arm_link7 ← camera2`，平移单位 m。相机内参由 `/right/camera/camera_info` 提供。 |
| `app/` | 连续控制、腕图识别、几何计算、录像编码及 HTML 模板。整目录一起复制。 |

绿十字的位置取决于手眼外参、指尖坐标和实测间隙。2 像素表示画面上两个中心的距离，实际指尖对准精度还需要用实物核对。
