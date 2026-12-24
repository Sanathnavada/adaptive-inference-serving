"""Do two independent streams actually finish sooner than one stream running the same work back to back?

speedup = serial_time / concurrent_time. About 1.0 means the GPU did not overlap the two workloads.
Each workload runs alone, then both serially on one stream, then each on its own stream."""

import torch

from common import emit, summary, timed

torch.backends.cudnn.benchmark = False


def matmul_work(n=2048, iters=8):
    a = torch.randn(n, n, device="cuda")
    b = torch.randn(n, n, device="cuda")
    return lambda: [a @ b for _ in range(iters)]


def small_matmul_work():
    a = torch.randn(256, 256, device="cuda")
    return lambda: [a @ a for _ in range(400)]


def model_work(name):
    import torchvision

    m = getattr(torchvision.models, name)().eval().cuda()
    x = torch.randn(8, 3, 224, 224, device="cuda")

    def run():
        with torch.inference_mode():
            m(x)
    return run


def compare(label, wa, wb):
    s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()

    def serial():
        wa()
        wb()

    def concurrent():
        with torch.cuda.stream(s1):
            wa()
        with torch.cuda.stream(s2):
            wb()
        # make the default stream wait for both so timing covers completion
        torch.cuda.current_stream().wait_stream(s1)
        torch.cuda.current_stream().wait_stream(s2)

    a, b, ser, con = timed(wa), timed(wb), timed(serial), timed(concurrent)
    r = {"A_alone": summary(a), "B_alone": summary(b), "serial": summary(ser), "concurrent": summary(con)}
    r["speedup_serial_over_concurrent"] = r["serial"]["median_ms"] / r["concurrent"]["median_ms"]
    r["ideal_overlap_speedup_bound"] = (r["A_alone"]["median_ms"] + r["B_alone"]["median_ms"]) / max(
        r["A_alone"]["median_ms"], r["B_alone"]["median_ms"])
    return label, r


if __name__ == "__main__":
    res = dict([
        compare("two_large_matmul_chains", matmul_work(), matmul_work()),
        compare("two_tiny_matmul_chains", small_matmul_work(), small_matmul_work()),
        compare("resnet50_plus_mobilenet", model_work("resnet50"), model_work("mobilenet_v3_large")),
    ])
    emit("streams", {"warmup": 5, "reps": 15}, res)
