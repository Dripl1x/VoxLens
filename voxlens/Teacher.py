import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from voxlens.Recognizer import Linear, Norm, Split, Attend, Valid, Speech
from voxlens.Decode import Decoder

def Targets(Unit, Text, Device):
    Values = [Unit.Tokens(S) for S in Text]
    Lengths = [len(Line) for Line in Values]
    Tokens = [torch.tensor(Line, dtype = torch.long) for Line in Values]
    Labels = pad_sequence(Tokens, batch_first = True, padding_value = -100).to(Device)
    Inputs = F.pad(Labels, (1, 0), value = Unit.End)
    Inputs = Inputs.masked_fill(Inputs < 0, Unit.End)
    Output = F.pad(Labels, (0, 1), value = -100)
    Size = torch.tensor(Lengths, dtype = torch.long, device = Device)
    Output.scatter_(1, Size[:, None], Unit.End)
    return Inputs, Output, torch.cat(Tokens).to(Device), Lengths

def Parallel(Head, States, Lengths, Inputs):
    W = Head.W
    N = Inputs.shape[1]
    Mask = Valid(Lengths, States.shape[1])[:, None, None]
    Causal = torch.ones(N, N, dtype = torch.bool, device = States.device).tril()
    X = W["embed.0.weight"][Inputs] * 32 + Head.Pos[None, :N]
    for I in range(6):
        K = f"decoders.{I}."
        Y = Norm(X, W, K + "norm1", 1e-12)
        Q, Key, V = Linear(Y, W, K + "self_attn.qkv").chunk(3, dim = -1)
        Z = Attend(Split(Q), Split(Key), Split(V), Causal)
        X = X + Linear(Z, W, K + "self_attn.linear_out")
        Y = Norm(X, W, K + "norm2", 1e-12)
        Q = Linear(Y, W, K + "src_attn.linear_q")
        Key, V = Linear(States, W, K + "src_attn.kv").chunk(2, dim = -1)
        Z = Attend(Split(Q), Split(Key), Split(V), Mask)
        X = X + Linear(Z, W, K + "src_attn.linear_out")
        Y = Norm(X, W, K + "norm3", 1e-12)
        H = F.relu(Linear(Y, W, K + "feed_forward.w_1"))
        X = X + Linear(H, W, K + "feed_forward.w_2")
    X = Norm(X, W, "after_norm", 1e-12)
    return Linear(X, W, "output_layer").float()

def Fixed(Device):
    Net = Speech(Device)
    if str(Device).startswith("cuda") and torch.cuda.is_bf16_supported():
        Net.Dtype = torch.bfloat16
        for Group in [Net.W, Net.Matrix]:
            for Name in Group:
                Group[Name] = Group[Name].to(Net.Dtype)
    return Net, Decoder(Net)

def TextLoss(Net, Search, States, Logits, Lengths, Text):
    Inputs, Output, Tokens, Size = Targets(Net.Unit, Text, Net.Device)
    Attn = Parallel(Search, States, Lengths, Inputs)
    Attention = F.cross_entropy(Attn.flatten(0, 1), Output.flatten(), ignore_index = -100)
    Scores = Logits.float().log_softmax(-1).transpose(0, 1)
    Ctc = F.ctc_loss(Scores, Tokens, Lengths.tolist(), Size, zero_infinity = True)
    return 0.8 * Attention + 0.2 * Ctc
