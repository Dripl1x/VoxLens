import numpy as np
import torch
from torch.nn import functional as F
import sentencepiece as spm
from voxlens.Signals import Checkpoint, Weights

class Vocabulary:
    def __init__(self):
        UnitFile = Checkpoint / "unigram5000_units.txt"
        Units = UnitFile.read_text(encoding = "utf-8").splitlines()
        self.Pieces = [""] + [Line.split()[0] for Line in Units] + [""]
        self.Values = {Token: I for I, Token in enumerate(self.Pieces)}
        self.Model = spm.SentencePieceProcessor(model_file = str(Checkpoint / "unigram5000.model"))
        self.End = len(self.Pieces) - 1

    def Tokens(self, Sentence):
        return [self.Values.get(Piece, 1) for Piece in self.Model.encode(Sentence.upper(), out_type = str)]

    def Text(self, Tokens):
        Words = "".join(self.Pieces[I] for I in Tokens)
        return " ".join(Words.replace("▁", " ").replace("<space>", " ").split())

    def Greedy(self, Logits, Lengths):
        Ids = Logits.argmax(dim = -1)
        Change = torch.ones_like(Ids, dtype = torch.bool)
        Change[:, 1:] = Ids[:, 1:] != Ids[:, :-1]
        Ids = Ids.masked_fill(~Change, 0).cpu().tolist()
        return [self.Text(Line[:N]) for Line, N in zip(Ids, Lengths)]

def Join(W, Prefix, Names, Target):
    for Part in [".weight", ".bias"]:
        W[Prefix + Target + Part] = torch.cat([W.pop(Prefix + Item + Part) for Item in Names])

def Linear(X, W, Name):
    return F.linear(X, W[Name + ".weight"], W[Name + ".bias"])

def Norm(X, W, Name, Eps = 1e-5):
    return F.layer_norm(X, (X.shape[-1],), W[Name + ".weight"], W[Name + ".bias"], Eps)

def Split(X):
    return X.unflatten(-1, (16, 64)).transpose(1, 2)

def Attend(Q, K, V, Mask = None):
    Result = F.scaled_dot_product_attention(Q, K, V, attn_mask = Mask)
    return Result.transpose(1, 2).flatten(2)

def Valid(Lengths, Size):
    Times = torch.arange(Size, device = Lengths.device)
    return Times[None] < Lengths[:, None]

class Speech:
    def __init__(self, Device = "cpu", Precise = False):
        self.Device = Device
        self.Dtype = torch.float32
        if str(Device).startswith("cuda") and not Precise:
            self.Dtype = torch.float16
        W = Weights("avsr.encoder.", Device, self.Dtype)
        self.Matrix = Weights("avsr.ctc.", Device, self.Dtype)
        self.Unit = Vocabulary()
        for I in range(24):
            Key = f"encoder.layers.{I}.attention."
            Join(W, Key, ["q_proj", "k_proj", "v_proj"], "qkv")
        P = "encoder.pos_conv_embed.conv."
        G = W.pop(P + "parametrizations.weight.original0").float()
        V = W.pop(P + "parametrizations.weight.original1").float()
        W[P + "weight"] = (V * G / torch.linalg.vector_norm(V, dim = (0, 1), keepdim = True)).to(self.Dtype)
        self.W = W

    def Project(self, Audio, Video, Mode = "av"):
        A = Linear(Audio.to(self.Dtype), self.W, "feature_extractor_audio.proj")
        V = Linear(Video.to(self.Dtype), self.W, "feature_extractor_video.proj")
        if Mode == "audio":
            V = torch.zeros_like(V)
        if Mode == "video":
            A = torch.zeros_like(A)
        return A, V

    def Encode(self, A, V, Lengths):
        W = self.W
        X = Norm(torch.cat([A, V], dim = -1), W, "layer_norm")
        X = Linear(X, W, "post_extract_proj")
        Mask = Valid(Lengths, X.size(1))
        X = X.masked_fill(~Mask[:, :, None], 0)
        P = "encoder.pos_conv_embed.conv."
        Pos = F.conv1d(X.transpose(1, 2), W[P + "weight"], W[P + "bias"], padding = 64, groups = 16)
        X = X + F.gelu(Pos[:, :, :-1].transpose(1, 2))
        for I in range(24):
            Name = f"encoder.layers.{I}."
            H = Norm(X, W, Name + "layer_norm")
            Q, K, V = Linear(H, W, Name + "attention.qkv").chunk(3, dim = 2)
            Y = Attend(Split(Q), Split(K), Split(V), Mask[:, None, None])
            X = X + Linear(Y, W, Name + "attention.out_proj")
            H = Norm(X, W, Name + "final_layer_norm")
            H = F.gelu(Linear(H, W, Name + "feed_forward.intermediate_dense"))
            X = X + Linear(H, W, Name + "feed_forward.output_dense")
        return Norm(X, W, "encoder.layer_norm")

    def Ctc(self, X):
        return Linear(X, self.Matrix, "ctc_lo")

    def Forward(self, Audio, Video, Lengths, Mode = "av"):
        A, V = self.Project(Audio, Video, Mode)
        States = self.Encode(A, V, Lengths)
        Logits = self.Ctc(States)
        return States, Logits

    @torch.no_grad()
    def Batch(self, Rows, Mode = "av"):
        Audio, Video, Lengths = Pack(Rows, self.Device)
        States, Logits = self.Forward(Audio, Video, Lengths, Mode)
        return self.Unit.Greedy(Logits, Lengths.tolist())

def Pack(Rows, Device):
    Lengths = [len(Sound) for Sound, Video in Rows]
    N = max(Lengths)
    A = np.zeros((len(Rows), N, 104), dtype = np.float32)
    V = np.zeros((len(Rows), N, 512), dtype = np.float32)
    for I, (Audio, Video) in enumerate(Rows):
        A[I, :len(Audio)] = Audio
        V[I, :len(Audio)] = Video[:len(Audio)]
    return torch.from_numpy(A).to(Device), torch.from_numpy(V).to(Device), torch.tensor(Lengths, device = Device)
