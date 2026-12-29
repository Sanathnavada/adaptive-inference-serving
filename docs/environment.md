# Environment

Local dev tier: WSL2, GTX 1650 (4 GB), Python 3.12, torch 2.14.1+cu130, torchvision 0.29.1+cu130.

The project venv (`.venv`) does not install torch. It adds a `.pth` file that exposes the site-packages of
`/home/sanath/projects/videduce/.venv`, which already holds the pinned torch build. The other project is only read.
To recreate: `uv venv --python 3.12`, write that path into `.venv/lib/python3.12/site-packages/zz_borrowed_videduce.pth`,
then `uv pip install -e .`. Run `adaptive-inference-serving doctor` to record exact versions, since the borrowed stack can change
if the other project upgrades. A rented host installs the `gpu` extra from the cu130 index instead.

## API stack (borrowed, installed versions)

fastapi 0.141.1, starlette 1.6.0, pydantic 2.13.5, uvicorn 0.53.0, h11 0.16.0. These are older than the candidate
versions named in the design (fastapi newer, pydantic 2.14.4, uvicorn 0.58.0). Nothing in the API depends on a
newer release; the P7 host should record whichever versions it installs. `adaptive-inference-serving serve` runs one uvicorn worker on
loopback (`asyncio` loop, `h11`), because the service process owns the GPUs.

P6 rented host (Vast.ai, 2x RTX 3090, 82 SMs, native Ubuntu 22.04 VM, root): NVIDIA driver 575.51.03 (CUDA 12.9), which is older than the host listing said and too old for the cu130 torch build, so the host
venv uses torch 2.14.1+cu126 and torchvision 0.29.1+cu126 (installed into the host project venv, not borrowed). Results from the host therefore come from a different torch build than the laptop's. Nsight Systems
2025.3.2 works and gives SM activity; Nsight Compute 2025.3.1 refuses to run on this driver (a newer driver or an older Nsight Compute is needed). DCGM profiling metrics are not available on GeForce cards.
