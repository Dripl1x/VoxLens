"""Обучаемые поправки к совместному представлению звука и движений губ."""
from pathlib import Path
from safetensors.torch import load_file
import torch
from torch import nn
from torch.nn import functional as F
from voxlens.Recognizer import Attend, Linear, Norm, Split, Valid

Root = Path(__file__).resolve().parents[1]

Levels = (-1,0,2,4,7,11,16,21)

class Change(nn.Module):
    def __init__(self, Width, Temporal=True):
        super().__init__()
        self.Squeeze = nn.Linear(1024,Width)
        self.Expand = nn.Linear(Width,1024,bias=False)
        self.Filter = nn.Conv1d(Width,Width,5,padding=2,groups=Width) if Temporal else None
        self.Drop = nn.Dropout(.08)
        nn.init.zeros_(self.Expand.weight)

    def forward(self, X, Mask):
        T = F.layer_norm(X,(1024,)).float()
        Z = self.Squeeze(T)
        if self.Filter is not None:
            V = Z.masked_fill(~Mask[:,:,None],0).transpose(1,2)
            Z = Z + self.Filter(V).transpose(1,2)
        Delta = self.Expand(self.Drop(F.silu(Z)))
        Scale = torch.sqrt(X.detach().float().square().mean(2,keepdim=True)+1e-6)
        return (Delta*Scale).masked_fill(~Mask[:,:,None],0).to(X.dtype)

class Bridge(nn.Module):
    def __init__(self, Width=64, Layers=Levels, Temporal=True):
        super().__init__()
        self.Layers = tuple(Layers)
        self.Updates = nn.ModuleDict({str(I):Change(Width,Temporal) for I in Layers})

    def Adjust(self, X, Mask, I, Strength):
        if I not in self.Layers:
            return X
        Delta = self.Updates[str(I)](X,Mask)
        return X+Delta*Strength

    def forward(self, Net, Audio, Video, Lengths, Strength=1.):
        W = Net.W
        A,V = Net.Project(Audio,Video)
        X = Norm(torch.cat([A,V],dim=-1), W, "layer_norm")
        X = Linear(X,W,"post_extract_proj")
        Mask = Valid(Lengths,X.size(1))
        X = X.masked_fill(~Mask[:,:,None],0)
        X = self.Adjust(X,Mask,-1,Strength)
        P = "encoder.pos_conv_embed.conv."
        Pos = F.conv1d(X.transpose(1,2),W[P+"weight"],W[P+"bias"],padding=64,groups=16)
        X = X + F.gelu(Pos[:,:,:-1].transpose(1,2))
        for I in range(24):
            Name = f"encoder.layers.{I}."
            H = Norm(X,W,Name+"layer_norm")
            Q,K,V = Linear(H,W,Name+"attention.qkv").chunk(3,dim=2)
            Y = Attend(Split(Q),Split(K),Split(V),Mask[:,None,None])
            X = X + Linear(Y,W,Name+"attention.out_proj")
            H = Norm(X,W,Name+"final_layer_norm")
            H = F.gelu(Linear(H,W,Name+"feed_forward.intermediate_dense"))
            X = X + Linear(H,W,Name+"feed_forward.output_dense")
            X = self.Adjust(X,Mask,I,Strength)
        States = Norm(X,W,"encoder.layer_norm")
        return States,Net.Ctc(States)

def Trained(Name = "VoxLens", Device = "cpu"):
    Model = Bridge()
    State = load_file(Root / "weights" / f"{Name}.safetensors", device = "cpu")
    Model.load_state_dict(State)
    return Model.to(Device).eval()
