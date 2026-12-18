# Lessons in AI from an Image Classifier

[![CI](https://github.com/jmamodeo/image-classifier-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/jmamodeo/image-classifier-lab/actions/workflows/ci.yml)

Train an image classifier, try it on new pictures, and compare runs on your own hardware. Use the sidebar **Outline** to go straight to **Training** or **Testing**, or start with **Lessons**.

Eight lessons use vision neuroscience to explain how a classifier works, starting with everyday experiences like catching a ball or recognizing a friend. You use the same Streamlit lab throughout. The lessons don't change your settings, start runs for you, or limit which controls you can use. No programming experience is needed.

## The curriculum

If light stops at the back of your eye, how does the picture get any farther? In Lesson 1, move a bright spot. The total number of pulses in the drawing stays the same, but a different group of cells sends the most pulses. Then try turning an X into a plus sign without changing any of the nine numbers that make up the picture.

![Lesson 1 illustration: a spot at the top of a card falls near the bottom of the retina. The three rows show 2, 2 and 7 pulses in the same interval.](docs/light.png)

Pick any numbered lesson, or share its address (for example, `?lesson=convolutions` for Lesson 3). The title and summary are always visible. Open **Lesson material**, which is collapsed by default, to go from a familiar experience to an investigation in the classifier. **Mark explored** adds a check mark beside the lesson in the picker and updates the count out of eight for this session. You can uncheck it at any time. There are no quizzes or prerequisites.

| Lesson | Starting point | In the lab |
| --- | --- | --- |
| 1. From light to numbers | How can electrical signals carry a picture? | Choose **Built-in shapes** and inspect the red, green and blue values across the edge of a drawing. No training yet. |
| 2. The artificial neuron | Do all incoming signals have the same influence? | Train a **Small** shapes model using **Pretrained**. Turn down one connection on paper and see what happens to a real score. |
| 3. From edges to objects | How much of a curve do you need to see to recognize it? | Follow a picture through an early filter and a later layer of the model you trained. |
| 4. Learning from experience | Your throw fell short. How much harder should you throw next time? | Change only the learning rate between runs and compare the training and validation curves. |
| 5. Learning versus memorizing | How do you recognize a dog you've never met? | Test on fresh shapes. Then try a red circle and an identical blue copy. Does the answer change? |
| 6. A lifetime of learning | How much did you already know the first time you saw a new kind of bird? | Choose **Built-in images** and **Large**. Train twice, first **Pretrained**, then **From Scratch**. Compare accuracy as time goes by. |
| 7. When perception goes wrong | How can you be so sure it's your friend and still be wrong? | Give a shapes model and a photo model the same bird. Compare each choice, its confidence and the mistakes across the collection. |
| 8. The physical cost of intelligence | What work is left each time you recognize a familiar face? | Change training batch size, then time one model on two sizes of test collection. Try other devices or precision settings where available. |

The eye and the pulse counts are illustrations, not recordings. When a lesson shows a model's scores, filters or mistakes, it uses the run selected in **Training History**. Trying a different weight or color in a lesson doesn't edit the model, replace a picture or add a run to **Testing History**.

### Comparing the two newest runs

By the time a friend points out the stripe above a bird's eye, you've spent years learning what beaks, wings and feathers look like. Lesson 6 asks what a similar head start buys a classifier. In **Pretrained**, earlier layers have learned from photographs and stay fixed while a new last layer learns your labels. In **From Scratch**, all layers start with random weights and can change. Both the starting point and how much can change are different.

As soon as there are two successful training runs, Lesson 6 automatically plots the **newest two**, even if you made them before opening the lesson or used the same mode twice. Each new run replaces the older one on the graph. Selecting another model or testing pictures doesn't change the pair.

Each point shows how many of the pictures set aside for validation the model got right after one more pass. The clock adds up training and validation time for that run, just like **Total training time** in Training History. It excludes setup, downloads and the extra step that refreshes stored averages in From Scratch. The table below the graph gives the same results in numbers.

Here's an example with two **From Scratch** CPU runs on Small shapes. Run 4 used batches of 2 and Run 5 used batches of 8. Both got all six validation drawings right by the second pass. After just one pass, they looked quite different.

![Run 5 got 100% after about 1.5 seconds and again at 2.8 seconds. Run 4 got 50% at 1.9 seconds and 100% at 3.8 seconds.](docs/run-comparison.png)

## Using the classifier

The **Training** and **Testing** cards each have **Images**, **History**, and **Results** sections. Train a ResNet-18 on drawings, a subset of CIFAR-10 (airplanes, automobiles and birds), or your own labeled images. Uploads start with three classes and support two to eight. Select a row in Training History to see its metrics and charts and to choose the model for Testing.

Both cards offer **Class Size** for **Built-in shapes** and **Built-in images**: **Small** by default (10 per class, 30 total), **Medium** (50 per class, 150 total), or **Large** (100 per class, 300 total). Each size previews a different set of thumbnails. Training counts are before the validation split. Testing uses fresh shape renders or curated photos from the official CIFAR-10 test split. It excludes exact copies of training and validation images and requires the selected count in all three classes. You can try a mismatched collection to see what the model does when its classes don't fit.

For Testing uploads, add as many sets as you need and fill in **Class expected** for any set you want scored. Click **Test images** to classify the whole collection. Every image gets a prediction and confidence; only labeled images count toward test accuracy. In Results, choose an expected class or **Unlabeled**, then use the slider to browse images in that group.

Each successful run goes to the top of its History table and is selected automatically. Both tables lead with accuracy, total time, hardware, and precision; scroll right for the dataset and saved settings while the run number stays visible. Testing History shows test accuracy on scored images, warmed-up time per image, and a copy of the model's training settings. Select a test row and click **View training run** to open its source row without training or testing again. Each card keeps the latest eight runs for the current session; the saved settings stay with a test run even after its source row ages out.

## What a run looks like

These screenshots show an earlier version of the lab, with eight drawings per class. The old **Transfer** and **Novel** labels now read **Pretrained** and **From Scratch**. Lesson 6 shows how many numbers the model can adjust for three classes: 1,539 in Pretrained mode and all 11,178,051 in From Scratch mode.

![Built-in circles, squares, and triangles, the parameter cards, and four augmented draws of a training square beside the validation square.](docs/augmentation.png)

On this five-epoch Pretrained run, mean loss fell on both sets. Training loss ended at 0.223 and validation loss at 0.258.

![Mean loss and accuracy for five epochs of transfer training on the built-in shapes.](docs/curves.png)

The same run averaged 1.07 seconds per training epoch and 16.8 images per second. The current lab shows these measurements in Lesson 8. They describe one run on one CPU, not a benchmark.

![After training: the timing line, the parameter sentence, and the loss and accuracy charts.](docs/run.png)

Rows of the confusion matrix are the true class. Per-class accuracy is the fraction of that class's held-out images labeled correctly. On two images per class, 100% is those two images.

![Validation confusion matrix and per-class accuracy, all three classes at 100% on two images each.](docs/confusion.png)

A new image takes the validation path: resize and normalize, with no flip and no rotation. The percent is the softmax share.

![A held-out circle classified as circle at 94.5% softmax share.](docs/prediction.png)

After training, choose **Precision** in the **Hardware** sidebar and click **Compare Core ML precision** in Lesson 8 to see the selected model's package size and verification results. Core ML verification and timing require macOS; PyTorch timing does not.

The earlier run used Pretrained mode, CPU, Adam at learning rate 0.001, batch size 4, 5 epochs, 20% holdout, seed 0, shuffle and augmentation on.

## Hardware controls and measurements

The **Hardware** sidebar has **Training**, **Testing**, and **Precision** controls. Training always uses float32 on CPU, CUDA, or Metal (MPS). **Test images** runs the selected Training History model on the chosen **Testing** hardware, even if it trained on a different device. Unavailable choices are disabled.

The **Testing** hardware controls apply to both collections and Lesson 8. CPU or GPU alone runs on float32 PyTorch, as in training. Combinations run on Core ML at the selected precision: CPU + GPU uses CPU_AND_GPU, CPU + Neural Engine uses CPU_AND_NE, and all three use ALL. Neural Engine requires CPU, Apple silicon, and Core ML. Core ML chooses where each layer runs, so a combination may not be faster. Without Core ML, Testing is a CPU/GPU choice like Training. The default is CPU.

To compare the wait, run the same collection and model with different Testing hardware. Every backend handles one image at a time. **Total testing time** includes setup, warm-up, and preparing saved previews; **Time per image** measures image preparation and prediction after warm-up. In Lesson 8, **Measure on-device inference** times repeated predictions on one validation image. Switch precision there to compare size, median latency, top-1 agreement, and the largest probability difference against float32 PyTorch.

Lesson 8 compares the space needed for the model's weights with the sizes of the results returned by its layers, using the current class count and batch size. More pictures in a batch mean more results but no extra weights. The results aren't all kept at once, so adding their sizes is not a measurement of peak memory.

Images per second come from the run: training images scored, divided by the time spent in the training pass, including loading the images and the optimizer step. Validation time is reported separately. When the run used CUDA, the page also reports the allocator's peak. CPU and Metal GPU (MPS) runs do not invent a peak.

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

In the hosted lab, click **Run locally** at the bottom of the **Settings** sidebar, choose your platform, and extract the download. Open the versioned folder (for example, `image-classifier-lab-v1.1.1`) and keep `app.zip` beside the launcher; there's no need to extract `app.zip` yourself. On Apple silicon, double-click `launch.command` in Finder. On Windows x64, right-click `launch.ps1` and choose **Run with PowerShell** if your system offers it. On Linux x64, open a terminal in that folder and run `./launch` (the launcher uses `curl`, `tar`, `unzip`, and `sha256sum`). Follow your system's normal security prompts or ask your administrator if running scripts is restricted.

The first launch needs internet access and installs Python and dependencies in your user data folder, without changing your system Python. The lab opens in your browser; keep the terminal open while you use it and press Ctrl+C there to stop. Later launches reuse the same version. **To update, download and extract the new package.**

**To uninstall**, stop the lab, then run `uninstall.command` on Mac, `uninstall.ps1` with PowerShell on Windows, or `./uninstall` on Linux. Confirm the location shown. It removes all the lab's installed versions, private Python and virtual environments, and private caches, including downloaded model weights and example images. It leaves the downloaded ZIP, extracted launch files, browser data, and any exports you saved elsewhere alone. Shared caches from older releases aren't deleted because other apps may use them.

On Windows and Linux, the first install includes CUDA 12.8 PyTorch libraries, which may take a large download. The same launcher uses the GPU if a compatible NVIDIA device and driver are available, or runs on CPU if not. Apple silicon uses Metal when available. After setup, built-in shapes in From Scratch mode work offline. Pretrained weights and built-in photos can require a first-use download.

For maintainers: the [Local launchers workflow](.github/workflows/standalone.yml) stages three versioned ZIPs with SHA-256 checksums. Each includes the same fixed app archive, so there is no separate source asset to upload. Run it manually or use `[stage launchers]` in the head commit message for an eligible push. Before publishing, test the scripts on the target systems, including real GPU hardware before claiming acceleration is verified. Upload the assets under a **new** release tag that matches the version in `pyproject.toml`. Set `IMAGE_CLASSIFIER_LAB_MACOS_DOWNLOAD_URL`, `IMAGE_CLASSIFIER_LAB_WINDOWS_DOWNLOAD_URL`, and `IMAGE_CLASSIFIER_LAB_LINUX_DOWNLOAD_URL` to those versioned download URLs. Leave an unset platform unavailable.

For private testing, stage from a worktree with `python packaging/archive.py --preview`, serve the artifacts on loopback, and point a loopback-bound Streamlit preview at the staged ZIPs. The archive server should return `Content-Disposition: attachment`. Use `python packaging/smoke.py --platform macos-arm64 --device gpu` (or `windows-x64`/`linux-x64` with `--device cpu-only` on CPU-only machines) with Playwright and Pillow installed for a clean install and browser smoke check.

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

One-line help on the sidebar controls still defines the setting under the cursor. The lessons are the longer explanation.

## Layout

```
main.py                               Streamlit entry point
image_classifier_lab/curriculum.py    lesson summaries, story blocks and investigations
image_classifier_lab/lesson_ui.py     lesson reader, interactions and optional progress
image_classifier_lab/observations.py  read-only model observations and training run measurements
image_classifier_lab/diagrams.py      the figures drawn in the lessons
image_classifier_lab/demos.py         the small calculations behind those figures
image_classifier_lab/measure.py       multiply-adds, memory parts, and timing summaries
image_classifier_lab/coreml.py        Core ML export, verification, and inference timing
image_classifier_lab/hardware.py      training and inference availability
image_classifier_lab/data.py          loading, the holdout, augmentation
image_classifier_lab/model.py         ResNet-18 and the parameter counts
image_classifier_lab/training.py      the loop, metrics, prediction
image_classifier_lab/insights.py      a few sentences about the finished curves
image_classifier_lab/plots.py         loss, accuracy, confusion, class shares
image_classifier_lab/examples.py      the built-in shapes
image_classifier_lab/explanations.py  one-line help for the sidebar settings
image_classifier_lab/content/         the lesson and explanation text, as TOML files (CC BY 4.0)
image_classifier_lab/content_files.py reads the content files and fills in the code's numbers
image_classifier_lab/ui.py            the page
CITATION.cff                          citation metadata
LICENSE                               MIT license (everything outside image_classifier_lab/content/)
LICENSE-CONTENT                       CC BY 4.0 (everything in image_classifier_lab/content/)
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

Changes go through a pull request into `main` once CI is green. Releases and DOIs are cut by the maintainer.

Tests build every model with `weights=None` and block the weight download, so they stay offline and on CPU. The suite drives the real page with Streamlit's `AppTest`, including a one-epoch training run, and `pytest --cov` fails if coverage of `image_classifier_lab` drops below the floor set in `pyproject.toml`. GitHub Actions runs an import smoke test, Ruff, and `pytest --cov` on Python 3.11, 3.12, and 3.13.

## Boundaries

- A few images are enough to move the curves. The holdout is then only a handful of images, so validation accuracy jumps around. Read the shape of the curves, and treat a perfect confusion matrix on two images per class as a demonstration.
- The percent beside a prediction is the softmax share across the classes you trained.
- Augmentation is a horizontal flip and a rotation of at most 15°.
- Pretrained mode trains the new final layer. The ImageNet backbone, including its BatchNorm statistics, stays fixed. That is the contrast the page is built to show.
- The optimizer is Adam for a fixed number of epochs.
- The example drawings differ in color and in outline, so a short run has an easy signal. They are a teaching set.
- The hardware counts cover convolutions and linear layers. They are not a full-chip benchmark, and the forward-output total is not peak memory.

## Citation

If you use this software, please cite it. GitHub's "Cite this repository" button uses [`CITATION.cff`](CITATION.cff).

## License

Copyright (c) 2025-2026 John Amodeo.

- **Teaching content**: everything in [`image_classifier_lab/content/`](image_classifier_lab/content/) (the lesson summaries, stories, investigations and sidebar help) is under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). See [LICENSE-CONTENT](LICENSE-CONTENT). Reuse is welcome with attribution to John Amodeo and a link to this repository.
- **Everything else**, including the code, this README, and the screenshots in `docs/`, is under the MIT license. See [LICENSE](LICENSE).

See the [CHANGELOG](CHANGELOG.md) for release history.
