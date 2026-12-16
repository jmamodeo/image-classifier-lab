# The Streamlit runner needs main.py as a readable script as well as an analyzed import.
import sys
from importlib.metadata import distributions
from pathlib import Path

from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
    copy_metadata,
)

root = Path(SPECPATH).parent
mac = sys.platform == "darwin"
exe_name = "Image Classifier Lab" if sys.platform != "linux" else "image-classifier-lab"
notices = [
    (str(dist.locate_file(path)), f"third-party/{path.parent.as_posix()}")
    for dist in distributions()
    for path in dist.files or ()
    if path.parts[0].endswith(".dist-info")
    and ("licenses" in path.parts or path.name.upper().startswith(("LICENSE", "NOTICE", "COPYING")))
]
# The torch wheel pulls some Linux CUDA libraries through cuda-toolkit extras,
# which the torch hook does not discover from its direct dependencies.
cuda_binaries = (
    collect_dynamic_libs("nvidia", search_patterns=["*.so", "*.so.*"])
    if sys.platform == "linux"
    else []
)

a = Analysis(
    [str(root / "packaging" / "launcher.py")],
    pathex=[str(root)],
    binaries=cuda_binaries,
    datas=[
        (str(root / name), ".") for name in ("main.py", "LICENSE", "LICENSE-CONTENT")
    ]
    + collect_data_files("image_classifier_lab")
    + collect_data_files("streamlit")
    + copy_metadata("streamlit", recursive=True)
    + notices,
    hiddenimports=["main", "coremltools"] + collect_submodules("streamlit"),
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=exe_name,
    console=not mac,
    upx=False,
)
bundle = COLLECT(exe, a.binaries, a.datas, name="image-classifier-lab", upx=False)
if mac:
    app = BUNDLE(bundle, name="Image Classifier Lab.app", bundle_identifier="io.github.jmamodeo.lab")
