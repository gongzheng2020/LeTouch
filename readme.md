# LeTouch

<div align="center">
    <td><img src="assets/letouch-1.jpg" width="500" alt="LeTouch 1"/></td>
</div>

A simple and low-cost visual-tactile sensor.

## Demo

<div align="center">
  <iframe src="//player.bilibili.com/player.html?bvid=BV1ci7W6mEbc&autoplay=0&high_quality=1" width="600" height="400" allowfullscreen="allowfullscreen" frameborder="0"></iframe>
  <p>LeTouch 演示</p>
</div>

<div align="center">
  <iframe src="//player.bilibili.com/player.html?bvid=BV1ci7W6mE1g&autoplay=0&high_quality=1" width="600" height="400" allowfullscreen="allowfullscreen" frameborder="0"></iframe>
  <p>力场检测演示</p>
</div>

## Hardware Design

### Mechanical Structure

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
    <td><img src="assets/GUI.png" width="500" alt="LeTouch 1"/></td>
</div>

### Tutorial

Coming soon
