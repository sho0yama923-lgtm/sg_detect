# sg_detect

Main analysis entry point: `sg.py`

Cellpose-related code is shared from `C:\Users\xiogo\projects\shared-tools\cellpose`.

## Layout

- `sg.py` - current stress granule detection pipeline.
- `run_detect.bat` - launches `sg.py` with the shared Cellpose Python environment.
- `run_cellpose.py` / `run_cellpose.bat` - generates cell masks in `SGmasks/`.
- `SGsamples/` - input images.
- `SGmasks/` - Cellpose masks paired with the sample images.
- `results/` - output images from the current pipeline.
- `legacy/` - older pipeline variants and their archived results.
