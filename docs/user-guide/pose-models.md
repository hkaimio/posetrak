# Pose models and their licences

Posetrak finds the body keypoints of each person with a pose model. Two families are available:

| Model | Keypoints | Notes |
|---|---|---|
| **SOMA-77** (`soma77-vitpose-h`) | 77 joint centres of NVIDIA's SOMA skeleton, including the fingers | The recommended model and the preselected one. Slower per person than RTMPose, with a flip test and a person-mask gate that make it steadier. |
| **RTMPose-133** (`rtmpose-l-133kp`), ViTPose-133 | 133 COCO whole-body surface landmarks | Used when SOMA-77 is not available; also has a separate hand refinement pass. |

## Getting the SOMA-77 weights

The SOMA-77 weights are NVIDIA's GEM-X 2D pose model. They are not part of Posetrak or its installer.
The first time you choose SOMA-77 (in the detection dialogs, in the segmentation panel's pose row, or with
`posetrak detect run`), Posetrak shows you the texts of two licences (both ship with Posetrak, so reading and accepting them
needs no internet connection; only the download does):

* the NVIDIA Open Model License Agreement, and
* the DINOv3 License Agreement (the model's image backbone is DINOv3).

If you accept both, the weights (about 3.4 GB) are downloaded from the `nvidia/GEM-X` repository on Hugging
Face into `~/.posetrak/models` (set `POSETRAK_MODEL_DIR` to put them elsewhere) and your acceptance is stored
beside them together with a hash of the licence texts you accepted. You are asked once, and again after an
update of Posetrak that ships a changed licence text.

If you decline, or the download is not possible, the run uses RTMPose-133 instead and the program tells you why.
Both models stay selectable at any time.

On the command line:

```
posetrak -s session.db detect run --capture <id> --sync-config <id> --start 12 --end 105
posetrak -s session.db detect run ... --accept-licences      # no terminal: accept the licences named above
posetrak -s session.db detect run ... --pose-model rtmpose-l-133kp
```

If you obtained the model file yourself under its licences, point `POSETRAK_SOMA77_MODEL` at its
`onnx/vitpose.onnx`; the download and the licence prompt are skipped.

### Half precision (FP16)

On a GPU, SOMA-77 runs at half precision (FP16): the model is about twice as fast as at full precision (FP32), and
pose detection as a whole about a third faster. The first run makes the FP16 model from the weights you downloaded and
accepted, which takes about half a minute and 7 GB of memory, and stores it (about 1.7 GB) in the model folder as
`gem-x/onnx/vitpose.fp16-<hash>.onnx`; the hash identifies the model it was made from. The keypoints differ from the
FP32 model's by a median of 0.05 px (99th percentile under 1 px) at 4K, and tracking results do not change
measurably. A run records the precision it used in its options. If the FP16 model cannot be made, the run uses the
FP32 model and says why in the log; on the CPU, runs always use FP32. To choose FP32:

```
posetrak -s session.db detect run ... --pose-precision fp32
```

### Batched hand detector

The hand pass finds the hands with a small detector that, as downloaded, takes one image at a time. The first run
makes a copy of it that takes many images per call and stores it in the model folder under `batched/`; it is made
from the file you downloaded, in well under a second. Pose detection with segmentation boxes is then about a third
faster. With YOLOX boxes the original detector stays, because there the copy's larger calls slowed the person detector down more than they saved. The hand boxes differ from the original detector's by hundredths of a pixel. A run records whether it used
the copy in its options; if the copy cannot be made, the run uses the original detector and says why in the log.

## Notices

Licensed by NVIDIA Corporation under the NVIDIA Open Model License.

Built with DINOv3.

The same notices are in **Help → About PoseTrak**. The licences forbid, among other things, processing video of
people without the legal authority and consent where it is required; Posetrak is meant for motion capture of
consenting performers.

## Running SOMA-77 on boxes you already have

`--seg-run RUN` takes the person boxes from a segmentation, and `--from-run RUN` reuses the boxes and track
ids of an earlier detection run, so a new pose model can be tried without detecting people again:

```
posetrak -s session.db detect run --capture <id> --sync-config <id> --start 12 --end 105 \
    --seg-run <seg run>              # boxes from the masks; heatmaps are gated by the person's mask
posetrak -s session.db detect run --capture <id> --sync-config <id> --start 12 --end 105 \
    --from-run <detection run>            # boxes and track assignments of that run
```
