# Figure settings

Use Arial, Times New Roman and Microsoft YaHei. Figure 8 uses Chrome or Chromium. The reference PDFs were generated on Windows with Chrome 146.

- Windows uses `%WINDIR%\Fonts`.
- On macOS and Linux, pass `--fonts /path/to/fonts` to `make_figures.py`. Include `times.ttf`, `timesbd.ttf`, `timesi.ttf`, `timesbi.ttf`, `msyh.ttc` and `msyhbd.ttc`.
- Set `CHROME_BIN` to the browser executable if it is outside the system path.

Add `--figures 3 5 9` to the [drawing command](../../README.md#generate-the-nine-figures) to select individual figures. Verification uses a complete set of nine PDFs. Add `--language both` to both commands to include Chinese PDFs in `results/figures/ZH/`.

[Rebuild inputs](../sources/README.md) · [Figure code](../../figures/)
