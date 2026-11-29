# Local data for emvoice

This folder holds files the GUI uses locally. Nothing here is a Hugging Face
weight dump, safetensors file, or pickle model.

- `librosa/` — example audio (`.ogg`) used by librosa/emvoice. Set
  `LIBROSA_DATA_DIR` to this directory (the GUI and `run_gui.bat` do this).
- `resampy/` — Kaiser resampling filter tables (`.npz`) copied from the
  installed `resampy` package.
- `index.json` — names of the local example files.

Refresh the files with:

```
.env\python.exe scripts\download_models.py
```
