# Changelog

## Unreleased

### Added

- The Training and Testing cards now have a **Model** heading for the existing section with the network diagram, between **Images** and **History**, and the Testing run button now reads **Test model** (previously **Test images**); the Testing History caption and README use the new name, and the README lists the Model section; a divider above each run button has equal spacing above and below the button.
- The Training card, just above **Train model**, and the Testing card, just above **Test images**, now show a friendly node diagram of the ResNet-18 network: the input picture, a **First look**, four stages of two blocks with shortcut connections (each stage in a faint panel), a **Summary**, and an **Answer** with one labeled output node per class. The input is labeled **Simple image**, **Complex image**, or **Your image**. On the Training card the diagram follows the current image option, the upload class cards (an unlabeled card shows its title, such as **Class 2**), and the **Learning mode**: in **Pretrained** only the final connections are highlighted as learning, and in **From Scratch** the whole network is. On the Testing card it shows the model selected in Training History, with that model's classes and image source, as a neutral gray-blue network without learning-mode highlighting; its legend explains only the shortcut connections. Uploads allow up to eight classes, and each one gets its own output node (seven or eight are stacked a little more tightly). Long class names are shortened with an ellipsis, with the full name in a tooltip.

### Changed

- The **Images** sections of the Training and Testing cards now start on **Simple images** instead of **Upload your own**.
- The Settings sidebar now starts collapsed.
- The **Testing** hardware "?" micro lesson is simpler: it no longer names Core ML, and it describes the Neural Engine as a processor built just for testing trained neural networks.
- **Testing** now chooses its backend automatically. On Apple silicon with Core ML available, it starts with CPU checked (Core ML CPU_ONLY). **Neural Engine** appears directly below CPU only while CPU is checked, and starts unchecked each time it appears; unchecking CPU clears it. GPU alone uses PyTorch on MPS. Without Core ML, and on other computers including Intel Macs, Testing offers the same CPU/GPU choice as Training. The **Precision** setting is removed: Core ML and PyTorch always use float32, and History records float32.
- The image options on the Training and Testing cards are now **Simple images**, **Complex images**, and **Upload your own** (previously Built-in shapes, Built-in images, and Upload images). Simple images are cartoon apples, oranges, and bananas drawn by the app in a simple style like the earlier shapes, with variation in size, position, tilt, and shade; apples and oranges look alike on purpose, and differ in color, in the apple's small dent, and in the apple's stem and leaf (oranges are plain round fruit). Complex images are the existing CIFAR-10 subset (airplanes, automobiles, and birds), downloaded once (about 170 MB) and cached, with an error on the card if the download fails, for example offline. CIFAR-10 (Krizhevsky, 2009) is a public dataset whose authors ask for a citation of their technical report; its page states no separate license. Upload your own works as before. The pre-recorded video lesson planned for later uses fruits as one of its teaching tools.
- The "?" help beside each Settings control in the sidebar (Training and Testing hardware, Precision, Learning mode, Learning rate, Batch size, Training epochs, Validation split, Shuffle, Augment, and Random seed) is now a short micro lesson. Each starts from an everyday example and explains in plain language what the setting is and what changing it does. The Learning rate help also says what Adam is.
- The Lessons section (its heading, progress bar, lesson picker, lesson material, and interactive lesson widgets) is no longer shown in the app for now. In its place, between the welcome and **Training**, a quiet caption reads **Video lesson coming soon**, where a pre-recorded video lesson will go later. The lesson documents in `app/content/lessons/` and the lesson reader in `app/lesson_ui.py` stay in the repository.
- The welcome subtitle under **Welcome to Image Classifier Lab** was removed.
- The **Testing** hardware and **Precision** help in the sidebar no longer refer to the measurements in Lesson 8.
- The browser tab is titled **Image Classifier Lab**.
- Built-in Training and Testing collections offer Small, Medium, and Large class sizes (30, 150, or 300 images), each with different thumbnails. Testing runs on the chosen sidebar hardware and records total testing time and warmed-up time per image.
- The lesson reader was reworked but isn't shown in the app yet.
- The learning modes are now called **Pretrained** (was Transfer) and **From Scratch** (was Novel) in the sidebar, the lessons, the run tables, and the README.
- `[project.urls]` in `pyproject.toml` now includes `Repository` and `Issues` links alongside `Homepage` and `Changelog`.
- The Python package is renamed to `image_classifier_lab`, matching the repository name, and the distribution name is now `image-classifier-lab`. Imports, the content folder (`image_classifier_lab/content/`, still CC BY 4.0), and the Core ML export file name (`image-classifier-lab.mlpackage`) follow the new name, and the page footer shows the app title.
- The lesson text and the sidebar explanations moved out of `image_classifier_lab/curriculum.py` and `image_classifier_lab/explanations.py` into TOML files under `image_classifier_lab/content/`, which ship inside the package. Everything in `image_classifier_lab/content/` is licensed under CC BY 4.0 (`LICENSE-CONTENT`); everything else stays MIT.
- The README Development section states that changes go through a pull request into `main` once CI is green, and that releases and DOIs are cut by the maintainer.
- Training and Testing each have Images, History, and Results sections. Testing shares Training's source picker, with fresh built-in drawings and CIFAR-10 test photos or multiple upload sets. **Test images** evaluates one collection with the training model selected in History and reports per-image predictions and accuracy for labeled images. Each successful run is selected at the top of its table; selecting an older run restores its saved results. Each card keeps eight runs per session.
- Saved training results display without warnings when their images or settings differ from the current setup.
- **Run locally** at the bottom of the Settings sidebar offers release-pinned downloads for Apple silicon, Windows x64, and Linux x64 in the hosted lab. Each keeps `app.zip` beside its launch and uninstall scripts. The first launch sets up private Python; uninstall removes the local lab, Python, environments, and app-owned caches. **Compare Core ML precision** and **Measure on-device inference** aren't available while the lessons are hidden.

## 1.1.1 - 2026-11-19

### Changed

- The page title, the README title, and the citation title are now "Lessons in AI from an Image Classifier".

## 1.1.0 - 2026-11-19

### Added

- A guided curriculum of eight sections, from pixels and a linear layer through convolutions, training dynamics, transfer learning, evaluation, and the hardware that runs the arithmetic. Each section states its objectives and has exercises that name which settings to change.
- Diagrams drawn in the app: channel values, softmax, a one-number step-size sketch, a hand-built filter, the residual block, and parameter and multiply-add counts read from this ResNet-18.
- Wall-clock time per training epoch and images per second on the learner's own run. Forward multiply-adds, parameter bytes, Adam state, and a forward-output parts list are computed from the model. A CUDA allocator peak is reported only when the run used CUDA.
- A Hardware sidebar for the training device, inference backends, and Core ML export precision, with reasons for disabled choices.
- Core ML classifier export in float32 or float16, with a downloadable package and validation agreement on macOS.
- An on-device inference section in the hardware lesson, with package sizes and machine-measured inference timings on macOS.
- Hardware exercises for CPU and GPU training, Neural Engine inference, export precision, and Core ML ALL.
- `coremltools` as a dependency, pinned to 9.0 in `requirements.txt`.
- AppTest coverage of the page and the lessons, and a CI coverage floor of 95%.
- README screenshots of the export step, the Hardware panel, and the Lesson 8 timing table, with CPU and Metal GPU training times and Core ML and PyTorch inference times measured on an Intel Mac Pro.

### Changed

- The concept panels on the main page are now the curriculum. One-line help remains on the settings.
- Lesson 8 times only the selected backends and uses the sidebar precision for the Core ML package. CPU_AND_NE is disabled without Apple silicon, and PyTorch timing works without Core ML.
- The version is 1.1.0.

## 1.0.0 - 2026-11-18

First teaching release of ImagePro.

### Fixed

- Novel mode trains every ResNet-18 parameter from random initialization. The previous code loaded random weights and then froze the backbone, so only the new final layer learned, on features that never moved.
- Augmentation runs when an image is loaded for a batch. Each epoch draws a new horizontal flip and a new small rotation. Previously the random transforms ran once at upload, and every epoch reused those same tensors.
- The plotted loss is the mean cross-entropy per image. Previously the chart showed the sum of per-batch means, which grew when the data was split into more batches.

### Added

- Two or more classes, with add and remove controls.
- A per-class validation holdout, and train versus validation loss and accuracy on one figure.
- A validation confusion matrix and per-class accuracy.
- Plain-language explanations for learning rate, batch size, epochs, transfer learning, augmentation, overfitting, confidence, the holdout, shuffle, and the seed.
- A seed that fixes initialization, the holdout, shuffle, and augmentation.
- A built-in set of circle, square, and triangle drawings so the app can be tried without photos.
- Parameter counts for both modes, shown before training.
- Tests, Ruff, and GitHub Actions on Python 3.11–3.13.

### Changed

- Dependencies are the ones the app imports: PyTorch, torchvision, Streamlit, Matplotlib, and Pillow.
- Number inputs and sliders replace free-text settings.
- Transfer mode loads ImageNet weights with the `weights=` argument. The deprecated `pretrained=` flag is gone.
- In transfer mode the frozen backbone's BatchNorm layers stay in evaluation mode, so their ImageNet statistics do not drift while the final layer trains.
