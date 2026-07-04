# LeTouch

<div align="center">
    <img src="assets/letouch-1.jpg" width="400" alt="LeTouch"/>
</div>

<p align="center">
  🌐 <a href="readme.md">中文</a> | <strong>English</strong>
</p>

A simple and low-cost visual-tactile sensor. The camera captures tactile information by tracking the deformation of an elastomer. The project covers the full development pipeline: mechanical design, circuit design, embedded programming, and host PC software.

## Demo

[Simple demo (Bilibili)](https://www.bilibili.com/video/BV1ci7W6mEbc/)：

https://github.com/user-attachments/assets/e8691a71-d529-41e4-b772-6f73d8c5128c

Below is a simple [force field detection demo (Bilibili)](https://www.bilibili.com/video/BV1ci7W6mE1g/):

https://github.com/user-attachments/assets/4c1b59a6-7140-442a-a034-c6b8a44701f1

## Hardware Design

### Mechanical Structure

<div align="center">
    <img src="assets/gripper_3d_model.png" width="350" alt="LeTouch Gripper 3D Model"/>
</div>

The 3D-modeled gripper mechanism is designed with SolidWorks. See [`3d_model/`](3d_model/) for details.

### Control Circuit

Based on the **PY32F002A** (ARM Cortex-M0+) microcontroller, it drives **WS2812** addressable RGB LEDs via SPI and supports online configuration of lighting modes and colors through a UART serial port.

- **Control Board** — main control circuit integrating MCU and peripheral interfaces

<div align="center">
  <table>
    <tr>
      <td><img src="assets/ctrl-board.png" width="300" alt="Control Board Front"/></td>
      <td><img src="assets/ctrl-board-2.png" width="300" alt="Control Board Back"/></td>
    </tr>
    <tr>
      <td align="center">Front</td>
      <td align="center">3D</td>
    </tr>
  </table>
</div>

- **LED Triangle Board** — a triangular array of 18 WS2812 LEDs

<div align="center">
  <table>
    <tr>
      <td><img src="assets/led-triangle-board.png" width="300" alt="LED Triangle Board Front"/></td>
      <td><img src="assets/led-triangle-board-2.png" width="300" alt="LED Triangle Board Back"/></td>
    </tr>
    <tr>
      <td align="center">Front</td>
      <td align="center">3D</td>
    </tr>
  </table>
</div>

PCB design files are created with LCEDA Pro and located in the [`pcb/`](pcb/) directory.

### Embedded Firmware

The firmware is in [`code/mcu/`](code/mcu/) and developed with Keil 5.

Key features:

- WS2812 LED driver (via SPI)
- UART serial command control (115200 baud)
- LED configuration save/load (on-chip Flash)

### GUI Host Software

A cross-platform web-based GUI is available in [`gui/GUI.html`](gui/GUI.html) for real-time LED control via the Web Serial API.
<div align="center">
    <img src="assets/GUI.png" width="500" alt="GUI"/>
</div>

### Tutorial

Coming soon
