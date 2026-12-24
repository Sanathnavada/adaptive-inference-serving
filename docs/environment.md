# Environment

Local dev tier: WSL2, GTX 1650 (4 GB), Python 3.12, torch 2.14.1+cu130, torchvision 0.29.1+cu130.

The project venv (`.venv`) does not install torch. It adds a `.pth` file that exposes the site-packages of
`/home/sanath/projects/videduce/.venv`, which already holds the pinned torch build. The other project is only read.
To recreate: `uv venv --python 3.12`, write that path into `.venv/lib/python3.12/site-packages/zz_borrowed_videduce.pth`,
then `uv pip install -e .`. Run `gpulab doctor` to record exact versions, since the borrowed stack can change
if the other project upgrades. A rented host installs the `gpu` extra from the cu130 index instead.
