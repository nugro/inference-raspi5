# Raspberry Pi Live Drowsiness Detection (Edge Impulse + Picamera2 + GPIO Alerts)

This Python program performs **real-time driver drowsiness detection** on a Raspberry Pi using:

- **Picamera2** for live image capture  
- **Edge Impulse model (.eim)** for on-device inference  
- **OpenCV** for bounding box drawing and display  
- **GPIO (LED + buzzer)** for alerts  
- **JSON logging** of bounding boxes and alert events  

---

## Features

- 🧠 Runs inference with an Edge Impulse `.eim` model  
- 🎯 Detects specific labels (default: `mata_terpejam`)  
- 📦 Saves bounding boxes (`.json`) and cropped frames (`.jpg`)  
- 🔴 Triggers **LED + buzzer alert** when PERCLOS threshold exceeded  
- 📓 Logs alerts with timestamps in JSON format  
- ⏻ Monitors Raspberry Pi **power button** for safe shutdown  
- 🧹 Graceful cleanup of GPIO and threads on exit  

---

## Requirements

### Hardware
- Raspberry Pi 5 (with active cooling recommended)  
- Pi Camera Module (v2, HQ, or compatible)  
- LED + buzzer wired to GPIO pins (`GPIO17` = LED, `GPIO27` = buzzer by default)  
- Optional: physical power button on `/dev/input/event0`

### OS & Packages
```bash
sudo apt update
sudo apt install -y python3-pip python3-opencv   python3-libcamera python3-picamera2 python3-numpy   python3-evdev python3-gpiod ffmpeg
```

### Python modules
```bash
pip install edge_impulse_linux
```

> `edge_impulse_linux` provides the `ImageImpulseRunner` for Edge Impulse `.eim` models.  

---

## Files Produced

- **Bounding boxes JSON** → `model_140_32.json`  
- **Cropped images** → `model_140_32/capture_00001.jpg` etc.  
- **Alert logs JSON** → `alert_log.json`  

---

## Configuration

At the top of the script, adjust as needed:

```python
model_file = "model_140_32.eim"   # Your Edge Impulse model file
rotation = 0                      # Camera rotation (0, 90, 180, 270)
img_width, img_height = 640, 480  # Inference resolution
allowed_labels = {"mata_terpejam"}  # Labels to track
frames_interval = 30              # Frame interval for PERCLOS
perclos_threshold_alert = 50      # % threshold for alert
perclos_threshold_log = 50        # % threshold for logging
led_pin = 17
buzzer_pin = 27
```

---

## Run

```bash
python3 main.py
```

- Press **`q`** to quit the OpenCV window.  
- The script also listens for **Ctrl+C** or system signals for cleanup.  
- If a **power button** is wired at `/dev/input/event0`, pressing it will also trigger cleanup.  

---

## PERCLOS Calculation

- `frames_interval` = 30 → checks every 30 frames  
- PERCLOS = (closed frames ÷ interval) × 100  
- If PERCLOS > threshold:
  - 🔔 Triggers buzzer + LED  
  - 📓 Logs event in `alert_log.json`

---

## GPIO Notes

The script uses **gpiod** (`gpiochip4` by default).  
Check available chips with:

```bash
gpiodetect
```

Adjust `chip = gpiod.Chip('gpiochipX')` if necessary.  

---

## Troubleshooting

- **No camera feed** → run `libcamera-hello` to verify camera works.  
- **Model not loading** → confirm `.eim` file path matches `model_file`.  
- **GPIO errors** → check that your user is in `gpio` group or run as root.  
- **High CPU usage** → lower resolution (`img_width, img_height`) or disable image enhancements.  

---

## Optional Image Preprocessing

Several functions are available but commented out:

- `adjust_brightness_contrast(img)`  
- `denoise_image(img)`  
- `apply_clahe(img)`  
- `gamma_correction(img)`  

Uncomment them in `main()` to experiment with robustness under different lighting conditions.  

---

## Logs Example

**Bounding boxes JSON (model_140_32.json)**:
```json
[
  {
    "label": "mata_terpejam",
    "x": 120, "y": 80, "width": 60, "height": 40,
    "confidence": 0.92,
    "fps": 28.5,
    "inference": 35.6,
    "timestamp": "2025-09-09 20:15:30"
  }
]
```

**Alert log (alert_log.json)**:
```json
[
  {
    "timestamp": "2025-09-09 20:16:05",
    "condition": "drowsiness",
    "percentage": 66.67
  }
]
```

---

## License

Apache-2.0.  
