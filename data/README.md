# Data

Datasets for Part 4. Large files are downloaded or built on your machine and kept out of Git
(see `.gitignore`). Check what you have with `uv run pfz data`.

| Dataset | Where it comes from | Used in |
|---|---|---|
| Handwritten digits (1,797 images, 8 x 8) | Bundled in `src/pfz/_data/digits.npz`. The Optical Recognition of Handwritten Digits dataset by E. Alpaydin and C. Kaynak, UCI Machine Learning Repository, licensed CC BY 4.0. | Module 34 |
| Fashion-MNIST (70,000 images, 28 x 28) | Downloaded by `uv run pfz data fashion` into `data/downloads/`. By Zalando Research (Xiao, Rasul and Vollgraf, 2017), MIT License. | Module 35, Project 11 |
| Python standard library text | Built by `uv run pfz data corpus` into `data/corpus/` from the Python installed on your computer, so nothing is downloaded. The Python source code is licensed under the PSF License. | Module 36 |
