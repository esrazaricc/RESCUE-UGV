# RESCUE-UGV R66

## Live Vision-Language-Action Integration

Release date: 19 December 2026

### System Architecture

- ESRA: ONNX-based VLA decision inference
- ARZU: RGB, thermal and depth sensor interface
- SEVDE: Gazebo simulation and monitoring panel
- SAHRA: Navigation and motion safety infrastructure

### Verified Results

| Metric | Result |
|---|---|
| ONNX replay parity | 10/10 |
| Live inference samples | 22/22 |
| Minimum inference latency | 10.62 ms |
| Maximum inference latency | 29.77 ms |
| Ground RGB stream | Approximately 2.09 Hz |
| Observed VLA action | EXPLORE |
| Physical motion authorization | Disabled |
| VLA execution mode | Shadow Mode |

### Current Capabilities

- Live ground RGB, thermal and depth input
- ROS 2 Jazzy sensor bridge
- CPU-based ONNX inference
- Gazebo simulation
- VLA decision logging
- Monitoring panel integration code
- Automatic VLA process startup
- Independent safety-constrained navigation

### Runtime Dependencies

- Ubuntu 24.04 / WSL2
- ROS 2 Jazzy
- Gazebo Harmonic
- Python 3.12
- NumPy 1.26.4
- ONNX Runtime 1.20.1
- OpenCV
- ROS cv_bridge
- ARZU V10 sensor bridge
- SEVDE R49 simulation environment
- Reference VLA ONNX model and replay bundle

External models and simulation assets must be
provided separately. This directory is not yet
a standalone installation package.

### Startup

    source /opt/ros/jazzy/setup.bash
    python3 run.py --check
    python3 run.py --gazebo-four

Monitoring panel:

    http://127.0.0.1:8765/

### Safety and Research Limitations

- Simulation-only research prototype.
- VLA does not authorize or execute robot motion.
- Navigation follows predefined observation points.
- Aerial-ground registration is not validated.
- Aerial VLA inputs remain masked.
- Semantic victim memory is not connected.
- Temporal state is reset between live inferences.
- Autonomous VLA navigation is not validated.
- STOP language-command reliability requires further testing.
- Panel live display requires end-to-end verification.
- No real-world deployment claim is made.
