# LeTouch 摄像头标定与仿真

以下命令均从 LeTouch 项目根目录执行。采集需要桌面窗口和带 GUI 的 OpenCV。已有原图可以直接做离线标定。

## 1. 准备

- 用最终装机的摄像头模组和采集模式。先确定装机时需要的对焦位置，然后锁定对焦，关闭数字变焦、动态裁切和电子防抖。若无法关闭相机内部校正，标定和实际使用保持同一个设置。
- 标定镜头时让摄像头直接看棋盘，避开反射镜、亚克力和硅胶。内参无法确定镜头相对于外壳的安装位置。
- [打印 A4 标定板](../../doc/LeTouch_calibration_A4.pdf)，选实际大小或 100%，关闭适应页面。用尺确认两端刻线相距 100 mm。裁一块保留白边，贴在平整硬板上，避免反光和卷曲。
- 每块均为 10 × 7 格，内角点 9 × 6。近距离可先试 3 mm 格，拍不全就换 2 mm，太小就试 5 或 10 mm。选择清晰且能拍全的尺寸，同一组照片固定用一块板。测量横向十格总长除以十得到实际格距，确认纵横打印比例一致。

检查环境。缺依赖时才在项目 Python 环境安装，采集端不要使用 headless 版本。

```bash
python3 -c 'import cv2, numpy, scipy, matplotlib, shapely; print(cv2.__version__)'
python3 -m pip install "opencv-python>=4.7" numpy scipy matplotlib shapely
```

## 2. 采图

Linux 下用以下命令确认设备编号及该设备支持的分辨率。示例使用 /dev/video0 和 800 × 480。参数按实际设备修改，脚本会拒绝宽高不匹配的画面。

```bash
v4l2-ctl --list-devices
v4l2-ctl -d /dev/video0 --list-formats-ext
python3 code/sensor_optics/calibrate_camera.py capture --device 0 --width 800 --height 480
```

固定相机，移动标定板。看到彩色角点完整排列，停稳后按空格，按 Q 或 Esc 结束。预览中的标记不会写入原图。默认追加到与脚本同级的 `code/sensor_optics/calibration/images/`，与当前工作目录无关。换格距、焦距或分辨率时换目录，采图和计算都指定同一个 `--images`。

建议在均匀漫射光下拍 30 张，三组姿态穿插拍摄，让验证集也包含不同姿态。

| 张数 | 位置和角度                                                                    |
| ---- | ----------------------------------------------------------------------------- |
| 6    | 板在中央，远近变化，让整块棋盘约占画面高度的 40% 到 80%。                     |
| 12   | 左、右、上、下及四角，尽量让内角点靠近边界，仍要拍全棋盘和白边。              |
| 12   | 分别绕水平轴和竖直轴倾斜约 15° 到 35°，加少量平面内旋转，保持远近两端清晰。 |

如果识别不到，检查画面是否只有一块棋盘，减小倾角，调整照明和板距。避免连续保存相同姿态。不裁剪、不旋转、不缩放、不额外去畸变。

## 3. 计算与检查

```bash
python3 code/sensor_optics/calibrate_camera.py fit --square-mm 3
```

把 3 改为单格实测毫米数。离线照片也可以用 `--images /path/to/photos` 指定目录。至少需要 12 张识别成功的图。每五张留出一张，只拟合其棋盘位姿，比较普通模型与鱼眼模型的像素误差。选择验证误差较小且能在画面边缘反投影的模型，再用全部有效图拟合。需要单独试验时可用 `--model fisheye --output code/sensor_optics/calibration/fisheye.json` 或 `--model pinhole --output code/sensor_optics/calibration/pinhole.json`。

- `code/sensor_optics/calibration/camera_coverage.png` 表示角点分布。若四角或边缘大块空白，补拍后重新计算。
- `code/sensor_optics/calibration/camera.json` 中的 `image_size` 按宽、高排列。K 的对角前两项是 fx、fy，第三列前两项是 cx、cy，单位为像素。D 的顺序见 `coefficient_order`，两种模型不能混用。
- `fov_deg` 使用原始画幅的外边界，水平和垂直视场取通过光轴的相应截面。`diagonal` 是左上到右下，`diagonal_other` 是右上到左下。黑边、圆形成像圈和角点覆盖不足会降低边缘估计可信度。
- `validation_rms_px` 可先争取小于 0.5 像素，这是排查参考。结合 `warnings` 和 `per_image_rms_px` 检查高误差照片。单次误差低仍可能存在外推偏差，建议另拍一组并用不同输出名比较两次视场角。
- 仅在本次 fit 成功后使用输出。如果计算失败，目录中可能还留有旧结果。

## 4. 根据真实摄像头的标定结果重新优化结构

在项目根目录运行以下命令，每次都从标定文件读取分辨率、镜头模型、内参和畸变系数，重新优化相机安装位置、安装角和反射镜角度，并计算所需镜长。

```bash
python3 code/sensor_optics/optimize_sensor_layout.py --calibration code/sensor_optics/calibration/camera.json --no-show
```

必须提供标定文件。默认光路截面对应原图竖直方向，若相机横向安装且光路截面对应原图水平方向，增加 `--view-axis horizontal`。

结果默认保存在标定文件所在目录。再次运行会更新同名结果。需要保留多组结果时，用 `--output "$PWD/code/sensor_optics/calibration/optimized_02"` 指定其他前缀。

- `optimized.png` 和 `optimized.pdf` 显示优化后的结构尺寸和光路。
- `optimized_stats.json` 记录相机光心、安装角、镜面角度、镜长、利用率和约束余量。检查 `objective_converged`，若为 false，则当前结果尚未确认收敛。
- `optimized_native.png` 保留相机原始方向。`optimized_camera.png` 与 `optimized_mask.png` 为旋转后的展示图，`optimized_preview.png` 汇总模拟画面与覆盖率。

内参标定不能确定光心在模组中的机械位置。优化仍以镜头前端中心近似光心，尺寸和成像面沿用脚本配置。程序未模拟透明层折射、外壳遮挡和景深。

模型参考 [OpenCV 相机标定](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html) 和 [OpenCV 鱼眼模型](https://docs.opencv.org/4.x/db/d58/group__calib3d__fisheye.html)。
