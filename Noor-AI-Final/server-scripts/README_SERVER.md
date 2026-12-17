# Noor AI – Windows server scripts

One-click scripts used to run Noor AI on the project laptop (Windows 11) and to share it online.
They expect this layout (as on the project laptop):

    Noor-AI-Server\                      <- these scripts
    Noor-AI-Server\Noor-AI-SIC-Final-Integrated\   <- the website/backend (this repository)
    Noor-AI-Final-Delivery\Noor-AI-Model-Assets\   <- large model files (not on GitHub)

`SETUP_NOOR` finds the Python environments (venv_main, venv_sign_rec, venv_tts), FFmpeg and the model files,
checks them by SHA-256 and writes `noor.local.json` (machine-specific, not committed).

| Double-click | What it does |
| --- | --- |
| `SETUP_NOOR.bat` | Once: prepares the folder and checks environments and model files |
| `START_NOOR.bat` | Starts the website + all models on this laptop: http://127.0.0.1:8000 |
| `START_NOOR_NGROK.bat` | Starts Noor and shares it at a fixed HTTPS ngrok link (needs a free ngrok account, ngrok 3.31+, `ngrok config add-authtoken ...` done by the user) |
| `START_NOOR_ONLINE.bat` | Alternative: Cloudflare quick tunnel, then localhost.run (did not work reliably from the project network) |
| `STOP_NOOR.bat` | Stops everything (website, model workers, online link) |
| `RUN_REAL_TESTS.bat` | Runs the 10 real-model checks (stop Noor first) |

No administrator rights or global installs are needed. No tokens or passwords are stored in these scripts;
the worker token is generated on every start. While online: laptop on, connected, lid open, window open.
Share the link only with the team and evaluators.
