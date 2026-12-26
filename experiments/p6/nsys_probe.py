import sys, torch, torchvision
dev = "cuda:0"
name, batch = sys.argv[1], int(sys.argv[2])
if name == "resnet50":
    m = torchvision.models.resnet50().eval().to(dev); x = torch.randn(batch, 3, 224, 224, device=dev)
elif name == "encoder":
    layer = torch.nn.TransformerEncoderLayer(512, 8, 2048, batch_first=True, norm_first=True)
    m = torch.nn.TransformerEncoder(layer, 6).eval().to(dev).half(); x = torch.randn(batch, 128, 512, device=dev, dtype=torch.float16)
else:
    m = torchvision.models.mobilenet_v3_large().eval().to(dev); x = torch.randn(batch, 3, 224, 224, device=dev)
with torch.inference_mode():
    for _ in range(20): m(x)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    for _ in range(30): m(x)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()
