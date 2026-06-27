# LeTouch

<div align="center">
  <table>
    <tr>
      <td><img src="assets/letouch-1.jpg" width="300" alt="LeTouch 1"/></td>
    </tr>
  </table>
</div>

A simple and low-cost visual-tactile sensor.

## Demo

<div align="center">
  <video src="https://github.com/gongzheng2020/LeTouch/raw/master/assets/letouch-example-1.mkv" width="600" controls></video>
  <p>LeTouch demo</p>
</div>

Below is a simple force field detection demo:

<div align="center">
  <video src="https://github.com/gongzheng2020/LeTouch/raw/master/assets/letouch-example-2.mp4" width="600" controls></video>
  <p>Force field detection demo</p>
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

### Turtial

coming soon
