# Lessons in AI from an Image Classifier

[![CI](https://github.com/jmamodeo/image-classifier-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/jmamodeo/image-classifier-lab/actions/workflows/ci.yml)

Train an image classifier, try it on new pictures, and compare runs on your own hardware, starting with **Training** and then **Testing**.

Lessons that use vision neuroscience to explain how a classifier works are hidden for now; a short video lesson will take their place. No programming experience is needed.

## The curriculum

The lessons are hidden in the app for now. Their files remain in the repository in [`app/content/lessons/`](app/content/lessons/).

## Using the classifier

The **Training** and **Testing** cards each have **Images**, **History**, and **Results** sections. Train a ResNet-18 on **Simple images** (cartoon apples, oranges, and bananas), **Complex images** (a subset of CIFAR-10: airplanes, automobiles, and birds), or **Upload your own** labeled images. Uploads start with three classes and support two to eight. Select a row in Training History to see its metrics and charts and to choose the model for Testing. Just above **Train model** and **Test images**, a node diagram shows the ResNet-18 network with one labeled output per class. The Training diagram follows the current images and Learning mode; the Testing diagram shows the classes and image source of the model selected in Training History, in neutral gray-blue without learning-mode highlighting.

Both cards offer **Class Size** for **Simple images** and **Complex images**: **Small** by default (10 per class, 30 total), **Medium** (50 per class, 150 total), or **Large** (100 per class, 300 total). Each size previews a different set of thumbnails. Training counts are before the validation split. Testing uses fresh fruit drawings or curated photos from the official CIFAR-10 test split. It excludes exact copies of training and validation images and requires the selected count in all three classes. You can try a mismatched collection to see what the model does when its classes don't fit.

For Testing uploads, add as many sets as you need and fill in **Class expected** for any set you want scored. Click **Test images** to classify the whole collection. Every image gets a prediction and confidence; only labeled images count toward test accuracy. In Results, choose an expected class or **Unlabeled**, then use the slider to browse images in that group.

Each successful run goes to the top of its History table and is selected automatically. Both tables lead with accuracy, total time, hardware, and precision; scroll right for the dataset and saved settings while the run number stays visible. Testing History shows test accuracy on scored images, warmed-up time per image, and a copy of the model's training settings. Select a test row and click **View training run** to open its source row without training or testing again. Each card keeps the latest eight runs for the current session; the saved settings stay with a test run even after its source row ages out.

## What a run looks like

These screenshots show an earlier version of the lab, with eight drawings per class. The old **Transfer** and **Novel** labels now read **Pretrained** and **From Scratch**. For three classes, the model adjusts 1,539 numbers in **Pretrained** mode and all 11,178,051 in **From Scratch** mode.

![Built-in circles, squares, and triangles, the parameter cards, and four augmented draws of a training square beside the validation square.](docs/augmentation.png)

On this five-epoch Pretrained run, mean loss fell on both sets. Training loss ended at 0.223 and validation loss at 0.258.

![Mean loss and accuracy for five epochs of transfer training on the built-in shapes.](docs/curves.png)

The same run averaged 1.07 seconds per training epoch and 16.8 images per second. These numbers describe one run on one CPU, not a benchmark. The current lab shows **Total training time** in Training History and Training Results.

![After training: the timing line, the parameter sentence, and the loss and accuracy charts.](docs/run.png)

Rows of the confusion matrix are the true class. Per-class accuracy is the fraction of that class's held-out images labeled correctly. On two images per class, 100% is those two images.

![Validation confusion matrix and per-class accuracy, all three classes at 100% on two images each.](docs/confusion.png)

A new image takes the validation path: resize and normalize, with no flip and no rotation. The percent is the softmax share.

![A held-out circle classified as circle at 94.5% softmax share.](docs/prediction.png)

When Testing uses Core ML, choose **Precision** in the **Hardware** sidebar to set float32 or float16. **Precision** is hidden when Testing uses PyTorch or no Testing device is selected. PyTorch inference always uses float32.

The earlier run used Pretrained mode, CPU, Adam at learning rate 0.001, batch size 4, 5 epochs, 20% holdout, seed 0, shuffle and augmentation on.

## Hardware controls and measurements

The **Hardware** sidebar has **Training**, **Testing**, and **Precision** controls. Training always uses float32 on CPU, CUDA, or Metal (MPS). **Test images** runs the selected Training History model on the chosen **Testing** hardware, even if it trained on a different device. Unavailable choices are disabled.

The **Testing** hardware controls apply to all Testing image collections, both built-in and uploaded. The lab chooses the Testing backend automatically. On Apple silicon with Core ML available, Testing starts with CPU checked and GPU unchecked. Neural Engine appears directly below CPU only while CPU is checked, and starts unchecked each time it appears. CPU alone uses Core ML CPU_ONLY, CPU + Neural Engine uses CPU_AND_NE, CPU + GPU uses CPU_AND_GPU, and all three use ALL. Neural Engine requires macOS 13 or later. Core ML chooses where each layer runs, so selecting more devices may not be faster. GPU alone on Apple silicon uses float32 PyTorch on MPS. If nothing is checked, **Test images** is disabled until CPU or GPU is selected. On other computers, or on Apple silicon without Core ML, Testing uses float32 PyTorch and offers the same CPU/GPU choice as Training, defaulting to CPU. GPU uses MPS on a Mac or CUDA when an NVIDIA GPU is detected, and is disabled when no supported GPU is available.

To compare the wait, run the same collection and model with different Testing hardware. Every backend handles one image at a time. Testing reports total testing time and time per image. **Total testing time** includes setup, warm-up, and preparing saved previews; **Time per image** measures image preparation and prediction after warm-up.

**Compare Core ML precision** and **Measure on-device inference** are unavailable while the lessons are hidden.

This earlier Hardware panel on an Intel Mac Pro (Xeon W-3245, AMD Radeon Pro W5700X, macOS 26.5.2) predates the current device controls:

![The Hardware sidebar panel with the NVIDIA GPU and Core ML CPU_AND_NE options greyed out and a reason under each.](docs/hardware-panel.png)

An earlier Lesson 8 on the same Mac, with the then-available Core ML settings in one timing table:

![Lesson 8 on an Intel Mac Pro: the on-device section, package size, and the timing table for the five available backends.](docs/hardware-timing.png)

The measurements below came from that Mac on 2026-11-19, with other programs running, so treat them as one machine on one afternoon, not a benchmark. PyTorch publishes no Intel Mac wheels after 2.2, so this run used Python 3.12.16, PyTorch 2.2.2, and coremltools 9.0 rather than the `requirements.txt` pins.

Training seconds per epoch on the built-in shapes (earlier runs, median of 3 epochs; 64 images per class gave 153 training images and 8 per class gave 18). Metal (MPS) is the Mac's Metal GPU:

| Mode | Training images | Batch | CPU s/epoch | Metal (MPS) s/epoch |
| --- | --- | --- | --- | --- |
| Pretrained | 18 | 4 | 0.314 | 0.149 |
| Pretrained | 153 | 4 | 2.386 | 1.146 |
| Pretrained | 153 | 16 | 2.158 | 0.486 |
| Pretrained | 153 | 64 | 1.669 | 0.340 |
| From Scratch | 18 | 4 | 0.708 | 0.614 |
| From Scratch | 153 | 4 | 6.069 | 4.949 |
| From Scratch | 153 | 16 | 4.296 | 1.719 |
| From Scratch | 153 | 64 | 3.431 | 1.421 |

The first From Scratch epoch on Metal with 18 images took 24.215 s against 0.612 s and 0.614 s for the next two, so the first epoch on a GPU can include one-time setup. The first epochs of the larger Metal runs were also slower than the later ones in some rows (for example From Scratch, batch 16: 6.786 s, then 1.712 s and 1.719 s).

Batch-one inference, median of 10 runs after 3 warmup runs, repeated 3 times (the range across the repeats). PyTorch rows pool all 6 repeats because PyTorch stays in float32:

| Backend | float32 package (ms) | float16 package (ms) |
| --- | --- | --- |
| Core ML CPU_ONLY | 23.010 to 23.779 | 25.311 to 25.757 |
| Core ML CPU_AND_GPU | 4.399 to 7.433 | 3.887 to 4.405 |
| Core ML ALL | 4.430 to 5.589 | 3.780 to 4.621 |
| PyTorch CPU (float32) | 23.650 to 36.953 | same pool |
| PyTorch Metal GPU (MPS, float32) | 13.506 to 14.813 | same pool |

The float32 package was 44,726,483 bytes and the float16 package 22,383,231 bytes. Both matched PyTorch's top-1 label on all six validation images. The largest probability difference was 9.31e-09 for float32 and 2.64e-04 for float16.

## Quickstart

### Try on your own hardware

In the hosted lab, click **Run locally** at the bottom of the **Settings** sidebar, choose your platform, and extract the download. Each download is a zip named for the app and version, such as `image-classifier-lab-1.1.1-macos.zip`, and contains `launch` and `uninstall`.

Open the `image-classifier-lab-<version>` folder. On Mac or Linux, run `./launch` in a terminal. On Windows, open PowerShell in that folder and run `powershell -ExecutionPolicy Bypass -File .\launch`.

`launch` downloads the latest code from this repository, creates a Python virtual environment, installs the packages in `requirements.txt`, and opens the lab in your browser. Keep the terminal open while you use it, and press Ctrl+C there to stop. Later launches fetch the latest code again and reuse the virtual environment.

To uninstall, stop the lab, then run `./uninstall` on Mac or Linux, or `powershell -ExecutionPolicy Bypass -File .\uninstall` on Windows. It removes the downloaded code and the virtual environment.

### From source

Python 3.11 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
# CPU-only machine: install the CPU builds of PyTorch first. Skip this line if you have an NVIDIA GPU.
pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
streamlit run main.py
```

`requirements.txt` pins the versions the app was tested with. The CPU builds satisfy those pins, so the last install keeps them. With a GPU, skip the PyTorch line and `pip install -r requirements.txt` takes the default PyTorch wheel.

The first Pretrained run downloads the ImageNet ResNet-18 weights, about 45 MB, from `download.pytorch.org`. From Scratch mode trains from random initialization and does not download weights.

## How a run works

1. Each class needs a label and at least two images, so one image can be held out and one can train. You can keep two to eight classes. The holdout is stratified: the same fraction of every class, at least one image each way. The seed chooses which images are held out.
2. Images are resized to 224×224. A training image may then be flipped left-right (probability 0.5) and rotated by up to 15°. That draw happens when the image is loaded for a batch, so each epoch can see a different view. Validation skips these changes. Both modes use the same ImageNet mean and standard deviation to rescale the numbers.
3. Pretrained mode loads `ResNet18_Weights.IMAGENET1K_V1`, replaces the 1000-way layer with one for your classes, freezes the backbone, and leaves its BatchNorm layers in evaluation mode. The ImageNet running statistics stay fixed while the new layer trains. From Scratch mode builds the same ResNet-18 with `weights=None` and trains every parameter. The new final layer starts random in both modes.
4. Adam steps on the trainable parameters. The plotted loss is the mean cross-entropy per image: the sum of the per-image losses divided by the number of images scored.
5. After each From Scratch epoch, BatchNorm's stored averages are recomputed from the training images. On a handful of images the default momentum would leave those averages near their initialization, and the validation loss would describe that mismatch. Pretrained mode leaves the ImageNet statistics where they are.
6. Training Results shows training and validation loss and accuracy, plus a confusion matrix and per-class accuracy on the holdout for the selected run. Use Training History to compare runs from a learning-rate sweep or a Pretrained versus From Scratch pair.
7. Prediction resizes and normalizes one image the same way as validation. The percent beside the label is that image's softmax share across your classes.

The seed sets initialization, the holdout, the shuffle order, and the augmentation sequence. The same seed on a CPU repeats the run. GPU kernels can still differ by a small amount.

Batch size starts at 2. ResNet-18's BatchNorm layers need more than one image in a batch. If the last training batch would be a single image, that image waits for another epoch rather than producing a NaN loss.

The "?" help on each sidebar control opens a short micro lesson. Like the lessons, it starts from an everyday experience and then explains in plain language what the setting is and what changing it does. The lessons, kept in the repository, go further.

## Layout

```
main.py                               Streamlit entry point
app/curriculum.py    lesson summaries, story blocks and investigations
app/lesson_ui.py     lesson reader, interactions and optional progress (kept, not shown for now)
app/observations.py  read-only model observations and training run measurements
app/diagrams.py      the figures drawn in the lessons
app/demos.py         the small calculations behind those figures
app/measure.py       multiply-adds, memory parts, and timing summaries
app/coreml.py        Core ML export, verification, and inference timing
app/hardware.py      training and inference availability
app/data.py          loading, the holdout, augmentation
app/model.py         ResNet-18 and the parameter counts
app/training.py      the loop, metrics, prediction
app/insights.py      a few sentences about the finished curves
app/plots.py         loss, accuracy, confusion, class shares
app/examples.py      the built-in fruits and scenes (and the older shape drawings)
app/explanations.py  micro-lesson help for the sidebar settings
app/content/         the lesson and explanation text, as TOML files (CC BY 4.0)
app/content_files.py reads the content files and fills in the code's numbers
app/ui.py            the page
CITATION.cff                          citation metadata
LICENSE                               MIT license (everything outside app/content/)
LICENSE-CONTENT                       CC BY 4.0 (everything in app/content/)
```

## Development

Contributor setup, for running the checks. Use it instead of the Quickstart install, in its own virtual environment. It installs the app in editable mode with the `dev` extras.

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"
ruff check .
ruff format --check .
pytest --cov
```

Tests build every model with `weights=None` and block the weight download, so they stay offline and on CPU. The suite drives the real page with Streamlit's `AppTest`, including a one-epoch training run, and `pytest --cov` fails if coverage of `app` drops below the floor set in `pyproject.toml`. GitHub Actions runs an import smoke test, Ruff, and `pytest --cov` on Python 3.11, 3.12, and 3.13.

## Boundaries

- A few images are enough to move the curves. The holdout is then only a handful of images, so validation accuracy jumps around. Read the shape of the curves, and treat a perfect confusion matrix on two images per class as a demonstration.
- The percent beside a prediction is the softmax share across the classes you trained.
- Augmentation is a horizontal flip and a rotation of at most 15°.
- Pretrained mode trains the new final layer. The ImageNet backbone, including its BatchNorm statistics, stays fixed. That is the contrast the page is built to show.
- The optimizer is Adam for a fixed number of epochs.
- The example drawings differ in color and in outline, so a short run has an easy signal. They are a teaching set. Simple images are cartoon apples, oranges, and bananas drawn by the app, with variation in size, position, tilt, and shade. Apples and oranges look alike on purpose, so the classifier has something interesting to confuse. Both are round, and they differ in color, in the apple's small dent, and in the apple's stem and leaf; oranges are plain round fruit without a stem or leaf.
- Complex images come from [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) (Krizhevsky, 2009), a public dataset of 32×32 photos. The lab downloads the archive (about 170 MB) once, the first time Complex images is chosen, and caches it. If the download fails, for example offline, the card shows an error and the other image options still work. CIFAR-10's authors ask that users cite their technical report; the dataset page states no separate license.
- The pre-recorded video lesson planned for later uses fruits as one of its teaching tools, so Simple images let learners connect the video with what they train and test here.

## Citation

If you use this software, please cite it. GitHub's "Cite this repository" button uses [`CITATION.cff`](CITATION.cff).

## License

Copyright (c) 2025-2026 John Amodeo.

- **Teaching content**: everything in [`app/content/`](app/content/) (the lesson summaries, stories, investigations and sidebar help) is under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). See [LICENSE-CONTENT](LICENSE-CONTENT). Reuse is welcome with attribution to John Amodeo and a link to this repository.
- **Everything else**, including the code, this README, and the screenshots in `docs/`, is under the MIT license. See [LICENSE](LICENSE).

See the [CHANGELOG](CHANGELOG.md) for release history.
