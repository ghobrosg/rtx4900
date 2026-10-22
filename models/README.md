# models/

| Folder | What | Origin | Licence |
|---|---|---|---|
| `frame_interp/` | OUR code: U-Net generators A/B/C, splatting, SEA-RAFT wrapper, datasets, metrics, losses | this project | course project |
| `SEA-RAFT/` | SEA-RAFT optical flow (vendored copy, unmodified apart from what the wrapper in `frame_interp/searaft.py` loads) | https://github.com/princeton-vl/SEA-RAFT | see `SEA-RAFT/LICENSE` |
| `AMT/` | AMT frame interpolation network and losses (vendored code only: no demo assets, no weights) | https://github.com/MCG-NKU/AMT at commit `70f988fbfc0d3d458beba1ee49caf876e57968fe` | CC BY-NC 4.0 (non-commercial), see `AMT/LICENSE`; this repository is private and shared only with the instructor |

Weights of third-party models are not copied here; they download automatically from Hugging Face (`MemorySlices/*` for SEA-RAFT, `lalala125/AMT` for AMT). See `../MODELS.md`.
Our scripts take the AMT folder as an argument: `--amt_dir models/AMT` (we also used an identical checkout at `../external/AMT`).
AMT and SEA-RAFT both define a top-level Python package called `utils`, so they cannot be imported in the same process (some scripts therefore run in two stages).
