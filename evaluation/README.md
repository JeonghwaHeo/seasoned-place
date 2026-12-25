# Evaluation

This document describes the evaluation code: how the scoring ground truth is built, what a method receives and writes,
and how a result is scored. It implements the protocol of Sec. 3.2 and Appendix C of the paper. All commands are run
from the root of the repository, and paths in the evaluation configs are relative to it.

The repository holds what the dataset does not: the definition files of the benchmark (evaluation sets, provided
ORB-SLAM3 trajectories, reference object vocabulary, thresholds) and the code. Everything else is read from the
released dataset.

## Repository layout

```
scripts/                 build.py, validate.py, evaluate.py (run from the repository root)
configs/                 evaluation configs, one per task (filled in as examples)
data/                    the dataset and the built ground truth (not tracked)
results/                 method outputs and score files (not tracked)
assets/                  figure of the main README
evaluation/
  config.py              reading and checking an evaluation config
  results.py             running an evaluation and writing the score file
  definitions/           fixed definition files; scores computed with changed files are marked in the score file
    evaluation_sets/     ct_set.yaml (CT1 sessions, CT2 pairs), st_set.yaml (ST pairs, ID / OOD, evaluation times)
    provided_trajectories/orbslam3/<place>/<session>/trajectory_<k>.txt
    vocabulary/reference_vocabulary.txt
    thresholds.yaml
  core/
    dataset/             reading the released dataset (manifest, metadata, sessions)
    definitions.py       reading the definition files
    tasks/<task>/        input.py (what a method receives), output.py (output files), evaluation.py
    tasks/formats.py     output files shared by the tasks; tasks/input_package.py: ST input package
    ground_truth/        scoring ground truth (scripts/build.py)
    metrics/             the metrics of Tab. 16
    conversion/          helpers to convert meshes, voxels and poses to the output formats
```

## Scripts

```bash
python scripts/build.py --device 2,3                     # several GPUs (indices as numbered by nvidia-smi)
python scripts/build.py --stages answers                 # only some of the stages
```

`scripts/build.py` renders the semantic mesh of every evaluated session at the ground-truth camera poses and compares
it with the measured depth (Appendix C.5, "Scoring ground truth"). It runs three stages, `sessions`, `pairs` and
`answers` (select some with `--stages`); `--dataset office=<folder> conference_room=<folder>` and `--out <folder>`
change the default folders. Items already built are skipped, so an interrupted build continues where it stopped.

`scripts/evaluate.py` runs on the CPU (set `SEASONED_PLACE_THREADS` to limit the threads it uses; default: all cores)
and takes `--result <file>` to write the score file elsewhere and `--skip-validation`.

## Inputs

Methods read the SPARSE capture of each session from the dataset and choose which frames and streams (RGB-D, IMU,
LiDAR) to use. The loaders in [`evaluation/core/tasks/`](core/tasks/) yield every RGB frame with its paired
depth frame and, if asked, a pose.

- **Initial pose.** By default every method receives the ground-truth camera pose of the first frame of the session.
  It does not affect the scores (each trajectory and each map is fitted to the ground truth before scoring).
- **Trajectories.** In the SLAM setting a method estimates the trajectory or uses the provided ORB-SLAM3 estimate, which
  has one file per map: the first map is placed in the room frame with the ground truth by the loader, later maps
  (sessions in which ORB-SLAM3 never merged its maps) stay in ORB-SLAM3's own frame. In the mapping setting the
  ground-truth trajectory is given.
- **ST input package** ([`input_package.py`](core/tasks/input_package.py)): the history up to p (scene and
  visit time of every session; for every gap whether its events were recorded and their types), the evaluation times,
  the events between p and c, and the task input of c. The context (none, time, events, time + events) withholds the
  times and / or the event types; whether a gap was recorded is given in every context. Nothing after p is handed
  out.

```python
from pathlib import Path
from evaluation.core.dataset import Place
from evaluation.core.definitions import Definitions
from evaluation.core.tasks.ct1.input import CT1Input
from evaluation.core.tasks.st2.input import ST2Input

definitions = Definitions()
office = Place(Path("data/seasoned_place/office"))
for s in definitions.ct_set.sessions["office"]:
    inp = CT1Input(office, definitions, s.session)
    T0 = inp.initial_pose()
    for f in inp.frames(trajectory="provided_orbslam3"):
        ...  # f.rgb_path, f.depth_path, f.t_ns, f.T_world_camera, f.map_index
pkg = ST2Input(office, definitions, "ood_01").package(context="time_events")
```

## Output formats

One folder per result (several folders = several seeds, averaged), with one subfolder per place (`office`,
`conference_room`). Session folders use the session ids of the dataset manifest (e.g. `DAY_05/EVENT_03_MEAL`), pair
folders the pair ids of [`evaluation_sets`](definitions/evaluation_sets/). A missing session or pair is a
failed run and is evaluated, not dropped (empty output in CT1, CT2, ST1; the state in p for every ST2 query; an empty
ST3 answer).

| Task | Files |
|---|---|
| CT1 | `<place>/<session>/map.ply`; SLAM setting with an estimated trajectory: `trajectory_<k>.txt` |
| CT2 | `<place>/<pair>/map_p.ply`, `map_c.ply`, `correspondences.json`; maps built with estimated trajectories: `trajectory_p/`, `trajectory_c/` with their `trajectory_<k>.txt` |
| ST1 | `<place>/<pair>/map.ply` (history ids kept), optional `correspondences.json`, `trajectory_<k>.txt` (SLAM setting) |
| ST2 | `<place>/<pair>.json`: `{"placements": [{"object_id": "12", "receptacle": "7" or "floor" or "absent"}, ...]}` |
| ST3 | `<place>/<pair>.json`: `{"events": ["MEETING", "MEAL"]}` (event types of the place, temporal order) |

- **`map.ply`**: binary or ASCII PLY with one vertex per point, `x y z` and `instance_id` (int). Points are in the world
  frame of the method; only the final map. Ties between objects (e.g. two objects with the same points) are broken by
  the order in which the objects first appear in the file. Any internal representation (meshes, voxels, Gaussians) is
  converted to points by the method ([`conversion/`](core/conversion/) has helpers).
- **`trajectory_<k>.txt`**: TUM format `t[s] x y z qx qy qz qw`, the pose of the colour optical frame in the world
  frame, at any times. Each pose is compared with the ground-truth pose at its time. One file per map: a method that
  ends with one map writes `trajectory_0.txt`; maps that are never merged go to `trajectory_1.txt`, ... in their own
  frames. The trajectory is fitted to the ground truth with the poses of the map that starts first; two or more files
  count as a tracking failure.
- **`correspondences.json`**: `{"correspondences": [{"p": 3, "c": 17, "F": [[...4x4...]]}, {"p": 5, "c": 9,
  "translation": [x, y, z]}, {"p": 8, "c": 2}]}`. `F` maps the object's points in the frame of map p to their place in
  the frame of map c; the pose change is optional (a correspondence without it is evaluated with the shift between the
  centres of the two shapes). Each object should appear in at most one correspondence; further correspondences of an
  object count as false positives.
- **ST1**: objects of the history keep their id (the instance id of the dataset under the ground-truth history);
  objects new to the history get ids that are not in it. Correspondences are the pairs of equal ids; their motions may
  be given in `correspondences.json` (`"p" == "c"`).

## Evaluation config

`scripts/evaluate.py` reads one YAML file per result; the score file keeps a full copy of it. The files in
[`configs/`](../configs/) are filled in as examples. `task`, `dataset`, `ground_truth`, `outputs` and `result` are
required.

```yaml
task: ct1                          # ct1 | ct2 | st1 | st2 | st3
name: My method (SLAM)
dataset: {office: data/seasoned_place/office, conference_room: data/seasoned_place/conference_room}
ground_truth: data/ground_truth
outputs: [results/my_method/ct1]   # one folder per seed
result: results/scores/my_method_ct1.json
setting: slam                      # ct1, st1: slam | mapping
trajectory: estimated              # estimated | provided_orbslam3 | ground_truth
trajectory_maps: all               # all | first
rgb_only: false                    # true: trajectories and maps are fitted with Sim(3)
```

- `setting` (CT1, ST1): `slam` or `mapping` (ground-truth trajectory given).
- `trajectory` (CT1, CT2, ST1): the trajectory the maps were built with: `estimated` (the method's own
  `trajectory_<k>.txt` files, used for the trajectory metrics and to place the maps), `provided_orbslam3` or
  `ground_truth`.
- `trajectory_maps`: `all` (default) evaluates the poses of every map of a trajectory; `first` only those of the map
  that starts first. Two or more maps count as a tracking failure either way.
- `rgb_only`, `output_scope` (CT2: `all_objects` or `changed_objects_only`), `map_alignment` (`none` when the maps are
  already in the room frame), `history` (ST1: `ground_truth` or `built`), `exclude_all_failed_sessions` (`false`: leave
  only diverged sessions out of APE and RPE, not every failed one) and `random_reference` (ST3: also report the expected
  scores of a random event type).

Thresholds are not set in the config; they are fixed in
[`evaluation/definitions/thresholds.yaml`](definitions/thresholds.yaml).

## Metrics

| Task | Metrics (Tab. 16) | Groups |
|---|---|---|
| CT1 | Instance F1 @0.25, @0.50; APE, RPE (t, r), tracking failures | per place |
| CT2 | matching P, R, F1; accuracy on added, removed, moved, all changed objects; motion accuracy @10, @20 | per place |
| ST1 | Instance F1 @0.25, @0.50; matching P, R, F1; accuracy on added, removed, moved, all changed | ID, OOD |
| ST2 | receptacle accuracy on moved, removed, added, all changed; change detection P, R, F1 | ID, OOD |
| ST3 | top-1, P, R, F1, exact match, number of types | ID, OOD |

Of the 42 ST pairs, 18 are in-distribution (ID) with their original timestamps and 24 are out-of-distribution (OOD)
with reassigned timestamps. Groups pool counts over their sessions or pairs (ST3: mean over pairs; trajectories: root
mean square over the evaluated poses of the sessions that did not fail). Several seeds are averaged metric by metric.
