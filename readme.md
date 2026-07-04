# LeTouch

<div align="center">
    <img src="assets/letouch-1.jpg" width="400" alt="LeTouch"/>
</div>

<p align="center">
  <strong>中文</strong> | <a href="readme.zh.md">English</a>
</p>

一种简单低成本的视觉触觉传感器。摄像头通过捕捉弹性体形变采集触觉信息。完成外壳建模、电路设计、嵌入式编程到上位机软件的全流程开发。

## 演示

[简单演示(B站链接)](https://www.bilibili.com/video/BV1ci7W6mEbc/)：

https://github.com/user-attachments/assets/e8691a71-d529-41e4-b772-6f73d8c5128c

以下是一个简单的[力场检测演示(B站链接)]([assets/letouch-example-2.mp4](https://www.bilibili.com/video/BV1ci7W6mE1g/))：

https://github.com/user-attachments/assets/4c1b59a6-7140-442a-a034-c6b8a44701f1

## 硬件设计

### 机械结构

<div align="center">
    <img src="assets/gripper_3d_model.png" width="350" alt="LeTouch"/>
</div>

使用 SolidWorks 设计的 3D 打印夹爪结构。详见 [`3d_model/`](3d_model/) 目录。

### 控制电路

主控采用 **PY32F002A**（ARM Cortex-M0+）微控制器，通过 SPI 驱动 **WS2812** 可寻址 RGB LED，并支持通过 UART 串口在线配置灯光模式和颜色。

- **控制板** — 集成 MCU 及外设接口的主控电路

<div align="center">
  <table>
    <tr>
      <td><img src="assets/ctrl-board.png" width="300" alt="控制板正面"/></td>
      <td><img src="assets/ctrl-board-2.png" width="300" alt="控制板背面"/></td>
    </tr>
    <tr>
      <td align="center">正面</td>
      <td align="center">3D 视图</td>
    </tr>
  </table>
</div>

- **LED 三角板** — 18 颗 WS2812 LED 组成的三角阵列

<div align="center">
  <table>
    <tr>
      <td><img src="assets/led-triangle-board.png" width="300" alt="LED 三角板正面"/></td>
      <td><img src="assets/led-triangle-board-2.png" width="300" alt="LED 三角板背面"/></td>
    </tr>
    <tr>
      <td align="center">正面</td>
      <td align="center">3D 视图</td>
    </tr>
  </table>
</div>

PCB 设计文件使用 LCEDA 专业版绘制，位于 [`pcb/`](pcb/) 目录。

### 嵌入式固件

固件位于 [`code/mcu/`](code/mcu/) 目录，使用 Keil 5 开发。

主要特性：

- WS2812 LED 驱动（通过 SPI）
- UART 串口命令控制（115200 波特率）
- LED 配置保存/加载（片内 Flash）

### GUI 上位机软件

提供基于 Web 的跨平台图形界面 [`gui/GUI.html`](gui/GUI.html)，可通过 Web Serial API 实时控制 LED。

<div align="center">
    <img src="assets/GUI.png" width="500" alt="GUI 界面"/>
</div>

### 教程

敬请期待
