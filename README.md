<h1 align="center">Seasoned Place: Benchmarking Spatial Understanding for Seasoned Robots</h1>

<p align="center">
  <a href="http://tentothepowerof3.github.io/">Jonguk Cheon</a><sup>1,*</sup>,
  <a href="https://jeonghwaheo.github.io/">Jeonghwa Heo</a><sup>1,*</sup>,
  <a href="https://seokjin0223.github.io/">Seokjin Park</a><sup>1</sup>,
  <a href="https://scholar.google.com/citations?user=GcEA69UAAAAJ&amp;hl=en">Yeonsoo Park</a><sup>1</sup>,
  <a href="https://gyeong-rak.github.io/">Gyeongrak Choe</a><sup>1</sup>,
  <a href="https://scholar.google.com/citations?user=TLQUwIMAAAAJ&amp;hl=ko">H. Jin Kim</a><sup>1</sup>,
  <a href="https://scholar.google.com/citations?user=7pvJoZoAAAAJ&amp;hl=en">Youngseok Jang</a><sup>2,&dagger;</sup>
  <br>
  <sup>1</sup>Seoul National University&emsp;<sup>2</sup>Korea Advanced Institute of Science and Technology
  <br>
  <sup>*</sup>Equal contribution&emsp;<sup>&dagger;</sup>Project lead and corresponding author
</p>

<p align="center">
  <a href="https://seasoned-place.github.io/"><img src="https://img.shields.io/badge/Project-Page-blue" alt="Project Page"></a>
  <a href="https://arxiv.org/abs/2612.41439"><img src="https://img.shields.io/badge/arXiv-2612.41439-b31b1b?logo=arxiv" alt="arXiv"></a>
  <a href="https://huggingface.co/datasets/Y-Jang/seasoned-place"><img src="https://img.shields.io/badge/%F0%9F%A4%97_Dataset-Hugging_Face-ffc107" alt="Dataset on Hugging Face"></a>
  <a href="https://seasoned-place.github.io/preseasoned-slam.html"><img src="https://img.shields.io/badge/Preseasoned--SLAM-Page-2ea44f" alt="Preseasoned-SLAM page"></a>
</p>

<p align="center">
  <img src="assets/teaser.png" width="100%" alt="Seasoned Place: object histories of one place and a seasoned robot that uses them">
</p>

**Seasoned Place** is a real-world benchmark for robots that operate repeatedly in one place: two rooms recorded in 180
sessions, with 362 object instances tracked across them and the events behind their changes. This repository links to
the dataset and holds the evaluation code of the five benchmark tasks.

## Dataset

The dataset is hosted on **[Hugging Face](https://huggingface.co/datasets/Y-Jang/seasoned-place)**. Each session
provides RGB-D, LiDAR and IMU recordings and the ground-truth trajectories, object poses and meshes. The dataset page
describes the sensors, the ground truth and the file formats.

| | Office | Conference room |
|---|---|---|
| Sessions | 119 | 61 |
| Object instances | 251 | 111 |
| Size | 627 GB | 227 GB |

### Download

```bash
# in the root of this repository
pip install -U huggingface_hub
hf download Y-Jang/seasoned-place --repo-type dataset --local-dir data/seasoned_place --exclude "*/SEMI/*"
python data/seasoned_place/unzip_all.py      # after the download has finished
```

This downloads 443 GB: everything except the SEMI captures, which the benchmark does not use. Without `--exclude`, the
whole dataset (854 GB) is downloaded. A copy stored elsewhere can be linked instead:
`mkdir -p data && ln -s /path/to/seasoned_place data/seasoned_place`.

```
data/
  seasoned_place/
    office/
    conference_room/
  ground_truth/             written by scripts/build.py (see Evaluation)
```

## Benchmark

| Task | What a method does | Evaluated on |
|---|---|---|
| CT1 semantic SLAM / mapping | map the objects of one session (and estimate the camera trajectory) | 75 sessions |
| CT2 cross-session change | find the corresponding objects of two sessions and their pose change | 75 session pairs |
| ST1 seasoned SLAM / mapping | map session c in the ids and world frame of the history | 42 session pairs (p,&nbsp;c) |
| ST2 seasoned prediction | predict the receptacle (or absence) of every unobserved object of c | 42 session pairs (p,&nbsp;c) |
| ST3 seasoned retrodiction | infer the event types between p and c | 42 session pairs (p,&nbsp;c) |

The conventional tasks (CT) use only the evaluated session or pair. The seasoned tasks (ST) also use the history of the
place up to the previous session p; c is the current session.

The evaluation protocol is specified in Sec. 3.2 and Appendix C of the paper. The inputs, output formats, evaluation
configs and metrics are described in [`evaluation/README.md`](evaluation/README.md).

For CT1 and CT2, we provide our reference system,
[Preseasoned-SLAM](https://github.com/tentothepowerof3/preseasoned_slam). Its export scripts write its outputs in the
format this benchmark reads, so they can be evaluated directly with the scripts below.

### Setup

```bash
conda env create -f environment.yml
conda activate seasoned-place
```

Python 3.10 or newer with numpy, scipy, PyYAML, openpyxl and Pillow; building the scoring ground truth also needs
NVIDIA Warp and an NVIDIA GPU.

### Evaluation

Run the scripts from the root of this repository. The files in [`configs/`](configs/) are filled in as examples, one
per task; copy one and set the paths and fields of your result.

```bash
# 1. build the scoring ground truth from the dataset (once; NVIDIA GPU) -> data/ground_truth
python scripts/build.py

# 2. check the output files of a result
python scripts/validate.py configs/ct1.yaml

# 3. evaluate the result: writes the score file and <score>.units.jsonl (per-session / per-pair values)
python scripts/evaluate.py configs/ct1.yaml
```

## Citation

```bibtex
@misc{cheon2026seasonedplace,
  title         = {{Seasoned Place}: Benchmarking Spatial Understanding for Seasoned Robots},
  author        = {Cheon, Jonguk and Heo, Jeonghwa and Park, Seokjin and Park, Yeonsoo and
                   Choe, Gyeongrak and Kim, H. Jin and Jang, Youngseok},
  year          = {2026},
  eprint        = {2612.41439},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.41439}
}
```

## License

The code in this repository is released under the MIT License; see [`LICENSE`](LICENSE). The dataset has its own
license, stated on its Hugging Face page.
