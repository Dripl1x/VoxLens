import math
import torch
from torch.nn import functional as F
from voxlens.Signals import Weights
from voxlens.Recognizer import Linear, Norm, Join, Split, Attend, Valid

def Initial(Logits):
    Blank = Logits[:, :, 0].cumsum(dim = -1)
    Nonblank = torch.full_like(Blank, -torch.inf)
    return Blank, Nonblank

def Extend(Logits, Last, Candidates, Blank, Nonblank, Lengths, End, First):
    All = torch.logaddexp(Blank, Nonblank)
    Char = Logits.gather(2, Candidates[:, None].expand(-1, Logits.shape[1], -1)).transpose(1, 2)
    Silence = Logits[:, :, 0].unsqueeze(1)
    Same = Last[:, None] == Candidates
    Prev = torch.where(Same[:, :, None], Blank[:, None, :], All[:, None, :])
    Start = -torch.inf
    if First:
        Start = 0.
    Source = F.pad(Prev[:, :, :-1], (1, 0), value = Start)
    Frame = Char.cumsum(dim = -1)
    Before = F.pad(Frame[:, :, :-1], (1, 0))
    NewChar = Frame + torch.logcumsumexp(Source - Before, dim = -1)
    Silent = Silence.cumsum(dim = -1)
    StartBlank = NewChar[:, :, :-1] - Silent[:, :, :-1]
    NewBlank = Silent + F.pad(torch.logcumsumexp(StartBlank, dim = -1), (1, 0), value = -torch.inf)
    Mask = Valid(Lengths, Logits.shape[1])
    Prefix = (Source + Char).masked_fill(~Mask[:, None], -torch.inf).logsumexp(dim = -1)
    Finish = All.gather(1, Lengths[:, None] - 1)
    Prefix = torch.where(Candidates == End, Finish, Prefix)
    Prefix = Prefix.masked_fill(Candidates == 0, -torch.inf)
    return Prefix, NewBlank, NewChar

class Decoder:
    def __init__(self, Network):
        self.Network = Network
        self.Device = Network.Device
        self.Dtype = Network.Dtype
        self.End = Network.Unit.End
        W = Weights("avsr.decoder.", self.Device, self.Dtype)
        for I in range(6):
            Name = f"decoders.{I}."
            Join(W, Name + "self_attn.", ["linear_q", "linear_k", "linear_v"], "qkv")
            Join(W, Name + "src_attn.", ["linear_k", "linear_v"], "kv")
        self.W = W
        Time = torch.arange(2048).float()[:, None]
        Angle = torch.exp(torch.arange(0, 1024, 2) * (-math.log(10000) / 1024))
        Pos = torch.stack([(Time * Angle).sin(), (Time * Angle).cos()], dim = -1)
        self.Pos = Pos.flatten(1).to(self.Device, self.Dtype)

    def Context(self, States, Beam):
        Context = []
        for I in range(6):
            Both = Linear(States, self.W, f"decoders.{I}.src_attn.kv")
            K, V = Both.repeat_interleave(Beam, dim = 0).chunk(2, dim = -1)
            Context.append((Split(K), Split(V)))
        return Context

    def Step(self, Last, Step, Context, Mask, Cache):
        W = self.W
        X = W["embed.0.weight"][Last, None] * 32 + self.Pos[Step]
        New = []
        for I in range(6):
            Key = f"decoders.{I}."
            Y = Norm(X, W, Key + "norm1", 1e-12)
            Q, K, V = Linear(Y, W, Key + "self_attn.qkv").chunk(3, dim = -1)
            KV = torch.cat([K, V], dim = -1)
            if Cache:
                KV = torch.cat([Cache[I], KV], dim = 1)
            New.append(KV)
            K, V = KV.chunk(2, dim = -1)
            Z = Attend(Split(Q), Split(K), Split(V))
            X = X + Linear(Z, W, Key + "self_attn.linear_out")
            Y = Norm(X, W, Key + "norm2", 1e-12)
            Q = Linear(Y, W, Key + "src_attn.linear_q")
            K, V = Context[I]
            Z = Attend(Split(Q), K, V, Mask)
            X = X + Linear(Z, W, Key + "src_attn.linear_out")
            Y = Norm(X, W, Key + "norm3", 1e-12)
            H = F.relu(Linear(Y, W, Key + "feed_forward.w_1"))
            X = X + Linear(H, W, Key + "feed_forward.w_2")
        Y = Norm(X[:, 0], W, "after_norm", 1e-12)
        return F.log_softmax(Linear(Y, W, "output_layer").float(), dim = -1), New

    @torch.no_grad()
    def Decode(self, States, Logits, Lengths, Beam = 3, Mix = 0.1):
        B, T = States.shape[:2]
        Device = self.Device
        C = max(int(1.5 * Beam), 2)
        Size = B * Beam
        Window = Lengths.repeat_interleave(Beam)
        Context = self.Context(States, Beam)
        Active = Valid(Window, T)[:, None, None]
        Ctc = Logits.float().log_softmax(-1).repeat_interleave(Beam, dim = 0)
        Blank, Nonblank = Initial(Ctc)
        Score = torch.full((B, Beam), -torch.inf, device = Device)
        Score[:, 0] = 0.
        History = torch.full((Size, T + 1), self.End, device = Device, dtype = torch.long)
        Best = History[::Beam].clone()
        BestScore = Score[:, -1].clone()
        BestScore.fill_(-torch.inf)
        Cache = []
        Batch = torch.arange(B, device = Device)
        for I in range(T):
            Last = History[:, I]
            Step, Keys = self.Step(Last, I, Context, Active, Cache)
            Step[:, 0] = -torch.inf
            Prob, Choices = Step.topk(C, dim = -1)
            Attention = Score.reshape(-1, 1) + Prob
            Prefix, NewBlank, NewChar = Extend(Ctc, Last, Choices, Blank, Nonblank, Window, self.End, I == 0)
            Joint = Attention * (1 - Mix) + Prefix * Mix
            Values, Index = Joint.view(B, Beam * C).topk(Beam, dim = -1)
            Flat = (Index + Batch[:, None] * (Beam * C)).flatten()
            Parents = Flat // C
            Tokens = Choices.flatten().index_select(0, Flat)
            History = History.index_select(0, Parents)
            History[:, I + 1] = Tokens
            Done = Tokens.reshape(B, Beam) == self.End
            EndValues = Values.masked_fill(~Done, -torch.inf)
            FinalScore, Winner = EndValues.max(dim = -1)
            Better = FinalScore > BestScore
            Best = torch.where(Better[:, None], History[Batch * Beam + Winner], Best)
            BestScore = torch.maximum(FinalScore, BestScore)
            Open = Values.masked_fill(Done, -torch.inf).max(dim = -1).values
            Complete = BestScore >= Open
            if bool(Complete.all()):
                break
            Score = Attention.flatten()[Flat].view(B, Beam).masked_fill(Done, -torch.inf)
            Blank = NewBlank.flatten(0, 1).index_select(0, Flat)
            Nonblank = NewChar.flatten(0, 1).index_select(0, Flat)
            Cache = [Value.index_select(0, Parents) for Value in Keys]
        Best = torch.where(torch.isfinite(BestScore)[:, None], Best, History[::Beam])
        return [self.Network.Unit.Text(Seq) for Seq in Best.tolist()]
