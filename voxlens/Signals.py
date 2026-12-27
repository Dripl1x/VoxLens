from pathlib import Path
import numpy as np
import scipy.fft
import torch
from torch.nn import functional as F
from safetensors import safe_open

Root = Path(__file__).resolve().parents[1]
Checkpoint = Root / "models" / "cocktail"
WeightFile = Checkpoint / "model.safetensors"

def Filters():
    MaxMel = 2595 * np.log10(1 + 8000 / 700)
    Mel = np.linspace(0, MaxMel, 28)
    Points = np.floor(513 * 700 * (10 ** (Mel / 2595) - 1) / 16000).astype(int)
    Matrix = np.zeros((257, 26))
    for I in range(26):
        Left, Peak, Right = Points[I:I + 3]
        Matrix[Left:Peak, I] = np.arange(Peak - Left) / (Peak - Left)
        Matrix[Peak:Right, I] = np.arange(Right - Peak, 0, -1) / (Right - Peak)
    return Matrix

MelBank = Filters()

def Banks(Signal):
    Samples = Signal.astype(np.float64)
    Samples[1:] -= 0.97 * Samples[:-1]
    Count = len(Signal) // 640
    Samples = np.pad(Samples, (0, 80))
    Frames = np.lib.stride_tricks.sliding_window_view(Samples, 400)[::160]
    Power = np.abs(scipy.fft.rfft(Frames, 512, axis = -1)) ** 2 / 512
    Energy = Power @ MelBank
    Energy[Energy == 0] = np.finfo(float).eps
    Result = np.zeros((4 * Count, 26), dtype = np.float32)
    Result[:len(Frames)] = np.log(Energy)
    Result = Result.reshape(-1, 104)
    Mean = Result.mean(axis = 1, keepdims = True)
    Scale = np.sqrt(Result.var(axis = 1, keepdims = True) + 1e-5)
    return (Result - Mean) / Scale

def Weights(Prefix, Device, Dtype):
    State = {}
    if not WeightFile.is_file():
        raise FileNotFoundError("Поместите веса AVSRCocktail в models/cocktail. Ссылки есть в VoxDemo.ipynb.")
    with safe_open(WeightFile, framework = "pt", device = "cpu") as Reader:
        for Name in Reader.keys():
            if Name.startswith(Prefix):
                Value = Reader.get_tensor(Name)
                State[Name[len(Prefix):]] = Value.to(device = Device, dtype = Dtype)
    return State

class Mouth:
    def __init__(self, Device = "cpu"):
        self.Device = Device
        self.Dtype = torch.float32
        if str(Device).startswith("cuda"):
            self.Dtype = torch.float16
        self.State = Weights("avsr.encoder.feature_extractor_video.resnet.", Device, self.Dtype)
        for Key, Value in self.State.items():
            if Value.ndim == 4:
                self.State[Key] = Value.contiguous(memory_format = torch.channels_last)

    def Norm(self, X, Name):
        W = self.State
        return F.batch_norm(X, W[Name + ".running_mean"], W[Name + ".running_var"],
                            W[Name + ".weight"], W[Name + ".bias"])

    @torch.no_grad()
    def __call__(self, X):
        W = self.State
        Size, Steps = X.shape[:2]
        X = X.to(device = self.Device, dtype = self.Dtype)
        X = (X[:, None] / 255 - 0.421) / 0.165
        X = F.conv3d(X, W["frontend3D.0.weight"], stride = (1, 2, 2), padding = (2, 3, 3))
        X = F.prelu(self.Norm(X, "frontend3D.1"), W["frontend3D.2.weight"])
        X = F.max_pool3d(X, (1, 3, 3), (1, 2, 2), (0, 1, 1))
        X = X.transpose(1, 2).reshape(Size * Steps, 64, 22, 22)
        X = X.contiguous(memory_format = torch.channels_last)
        for Stage in range(1, 5):
            for Block in range(2):
                Name = f"trunk.layer{Stage}.{Block}."
                Jump = 1
                Shortcut = X
                if Stage > 1 and Block == 0:
                    Jump = 2
                    Shortcut = F.conv2d(X, W[Name + "downsample.0.weight"], stride = 2)
                    Shortcut = self.Norm(Shortcut, Name + "downsample.1")
                X = F.conv2d(X, W[Name + "conv1.weight"], stride = Jump, padding = 1)
                X = F.prelu(self.Norm(X, Name + "bn1"), W[Name + "relu1.weight"])
                X = F.conv2d(X, W[Name + "conv2.weight"], padding = 1)
                X = F.prelu(self.Norm(X, Name + "bn2") + Shortcut, W[Name + "relu2.weight"])
        return X.mean(dim = (2, 3)).reshape(Size, Steps, 512)

    def Read(self, Frames):
        Items = []
        for Left in range(0, len(Frames), 80):
            Start = max(0, Left - 2)
            Right = min(Left + 80, len(Frames))
            Chunk = np.array(Frames[Start:Right + 2], copy = True)
            Encoded = self(torch.from_numpy(Chunk)[None])[0]
            Items.append(Encoded[Left - Start:Right - Start])
        return torch.cat(Items).float().cpu().numpy()
