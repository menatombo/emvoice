# Compute emotion expression-related voice features

[![github license badge](https://img.shields.io/github/license/mexca/emvoice)](https://github.com/mexca/emvoice)
[![RSD](https://img.shields.io/badge/rsd-emvoice-00a3e3.svg)](https://www.research-software.nl/software/emvoice)
[![DOI](https://zenodo.org/badge/665993095.svg)](https://zenodo.org/badge/latestdoi/665993095)
[![fair-software badge](https://img.shields.io/badge/fair--software.eu-%E2%97%8F%20%20%E2%97%8F%20%20%E2%97%8F%20%20%E2%97%8F%20%20%E2%97%8B-yellow)](https://fair-software.eu)
[![workflow scq badge](https://sonarcloud.io/api/project_badges/measure?project=mexca_emvoice&metric=alert_status)](https://sonarcloud.io/dashboard?id=mexca_emvoice)
[![workflow scc badge](https://sonarcloud.io/api/project_badges/measure?project=mexca_emvoice&metric=coverage)](https://sonarcloud.io/dashboard?id=mexca_emvoice)
[![Documentation Status](https://readthedocs.org/projects/emvoice/badge/?version=latest)](https://emvoice.readthedocs.io/en/latest/?badge=latest)
[![build](https://github.com/mexca/emvoice/actions/workflows/build.yml/badge.svg)](https://github.com/mexca/emvoice/actions/workflows/build.yml)
[![cffconvert](https://github.com/mexca/emvoice/actions/workflows/cffconvert.yml/badge.svg)](https://github.com/mexca/emvoice/actions/workflows/cffconvert.yml)
[![sonarcloud](https://github.com/mexca/emvoice/actions/workflows/sonarcloud.yml/badge.svg)](https://github.com/mexca/emvoice/actions/workflows/sonarcloud.yml)
[![markdown-link-check](https://github.com/mexca/emvoice/actions/workflows/markdown-link-check.yml/badge.svg)](https://github.com/mexca/emvoice/actions/workflows/markdown-link-check.yml)
[![black code style badge](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

**emvoice** is a Python package for computing emotion expression-related features from speech. It uses similar algorithms as [Praat](https://www.praat.org) and [openSMILE](https://github.com/audeering/opensmile/) and includes methods from [librosa](https://librosa.org/doc/latest/index.html). Most low-level descriptor features from the extended Geneva Minimalistic Acoustic Parameter Set ([eGeMAPS](https://ieeexplore.ieee.org/stamp/stamp.jsp?arnumber=7160715)) are implemented.

This repository also includes a desktop GUI. Use it to open an audio file, extract features, inspect plots and frame values, and export a CSV.

## Get the code

Clone the repository (or download a zip and unpack it), then open a terminal in the `emvoice` folder:

```console
git clone https://github.com/mexca/emvoice.git
cd emvoice
```

Python 3.7 or newer is required. Python 3.10 is a good default.

## Windows: run the GUI with `run_gui.bat`

`run_gui.bat` starts the GUI with the conda environment in `.env` and points librosa at `models\librosa`. If that folder is empty, the script downloads the example audio first.

### 1. Install Miniconda

Install [Miniconda](https://docs.conda.io/en/latest/miniconda.html) for Windows if you do not already have conda.

### 2. Create the `.env` environment (first time only)

Open **Anaconda Prompt** or PowerShell in the `emvoice` folder and run:

```console
conda create -p .env python=3.10 -y
.env\python.exe -m pip install --upgrade pip
.env\python.exe -m pip install .
.env\python.exe -m pip install matplotlib
```

This puts `python.exe` at `.env\python.exe`, which is what the `.bat` file looks for. A normal `python -m venv` environment will not work with `run_gui.bat`, because that layout stores Python under `.env\Scripts\`.

### 3. Start the GUI

Double-click `run_gui.bat`, or run it from a prompt:

```console
run_gui.bat
```

A console window stays open while the GUI runs. If Python is missing from `.env`, the script prints an error and waits for a keypress.

### 4. Use the GUI

1. Click **Browse** and pick an audio file (`.wav`, `.ogg`, `.flac`, `.mp3`, and similar), or choose a **Local example** and click **Load example**.
2. Optionally change `frame_len`, `hop_len`, and the pitch range.
3. Click **Extract features**.
4. Check the **Plots**, **Summary**, and **Frames** tabs.
5. Click **Export CSV** to save the frame-level table.

Example files live under `models\librosa`. They are ordinary audio (`.ogg`) plus resampling tables (`.npz`). There are no Hugging Face weights, safetensors, or pickle files. To refresh them later:

```console
.env\python.exe scripts\download_models.py
```

## Linux: install and run the GUI

These steps use a virtual environment. They work on Ubuntu, Debian, Fedora, and similar distributions.

### 1. Install system packages

**Ubuntu / Debian:**

```console
sudo apt update
sudo apt install -y python3 python3-venv python3-pip python3-tk libsndfile1
```

**Fedora:**

```console
sudo dnf install -y python3 python3-pip python3-tkinter libsndfile
```

`python3-tk` / `python3-tkinter` is required for the GUI. `libsndfile` is required to load audio.

For MP3 and some other compressed formats, also install ffmpeg:

```console
sudo apt install -y ffmpeg
```

### 2. Create a virtual environment and install emvoice

From the `emvoice` folder:

```console
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install .
python -m pip install matplotlib
```

`matplotlib` is used by the GUI plots. The `emvoice` install pulls in `librosa`, `numpy`, `scipy`, and `scikit-learn`.

### 3. Download local example audio

```console
python scripts/download_models.py
```

This writes example `.ogg` files into `models/librosa` and copies resampling tables into `models/resampy`. Skip this step only if you already have those files and will open your own audio.

### 4. Start the GUI

```console
export LIBROSA_DATA_DIR="$PWD/models/librosa"
export PYTHONPATH="$PWD"
python gui/app.py
```

Keep the virtual environment activated (`source .venv/bin/activate`) when you run this. Use the GUI the same way as on Windows: browse or load an example, extract features, inspect the tabs, export CSV if you want the frame table.

To start it again later:

```console
cd /path/to/emvoice
source .venv/bin/activate
export LIBROSA_DATA_DIR="$PWD/models/librosa"
export PYTHONPATH="$PWD"
python gui/app.py
```

### Linux troubleshooting

- **`No module named 'tkinter'`** — install `python3-tk` (Debian/Ubuntu) or `python3-tkinter` (Fedora), then retry.
- **`No module named 'matplotlib'`** — with the venv active, run `python -m pip install matplotlib`.
- **Audio fails to load** — install `libsndfile1` / `libsndfile`. For MP3, install `ffmpeg`.
- **Example missing** — run `python scripts/download_models.py` with the venv active.

## Use emvoice as a Python library

You can also install the package without the GUI:

```console
pip install emvoice
```

Development version from this repository:

```console
git clone https://github.com/mexca/emvoice.git
cd emvoice
python -m pip install .
```

See the [examples](https://emvoice.readthedocs.io/en/latest/examples.html) and the [documentation](https://emvoice.readthedocs.io/en/latest/index.html) on Read the Docs.

## Contributing

If you want to contribute, see the [contribution guidelines](CONTRIBUTING.md).

## Credits

This package was created with [Cookiecutter](https://github.com/audreyr/cookiecutter) and the [NLeSC/python-template](https://github.com/NLeSC/python-template).
