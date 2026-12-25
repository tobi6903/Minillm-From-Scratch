"""Bundle the code (no data, runs or environment) for upload to Kaggle."""

import os
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INCLUDE = ["minillm", "scripts", "configs", "tests"]


def main():
    target = os.path.join(ROOT, "minillm-code.zip")
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        for top in INCLUDE:
            for folder, _, files in os.walk(os.path.join(ROOT, top)):
                for name in files:
                    if name.endswith((".py", ".json")):
                        path = os.path.join(folder, name)
                        z.write(path, os.path.relpath(path, ROOT))
    print("wrote", target)


if __name__ == "__main__":
    main()
