# Changelog

## v0.1.0
- Real-time `journalctl -o json` streaming with binary message & ANSI escape handling
- Drain3 template parser + 15s/5s sliding-window feature extractor (`UNSEEN` bucket, Shannon entropy)
- Unsupervised Isolation Forest & PyTorch Autoencoder with 60/20/20 chronological calibration
- Safe isolated fault-injection runner (`ssh_bruteforce`, `oom_kill`, `failing_service`)
- FastAPI live dashboard (`/`, `/api/state`, `/health`)
