"""Живые субтитры для нескольких лиц по общему звуку.

Каждые 0,64 с обе модели заново читают последние секунды записи. Слово закрепляется, когда два прохода
подряд дали его одинаково, и после этого больше не меняется. Остальные слова считаются черновиком.
"""
from dataclasses import dataclass, field

import numpy as np
import torch
from torch.nn import functional as F

from voxlens.Bridge import Trained
from voxlens.Decode import Decoder
from voxlens.Recognizer import Pack, Speech
from voxlens.Signals import Mouth

Rate = 25
Step = 16
Ahead = 2
Window = 225
Recent = 100
Longest = 300
Names = ("base", "vox")


@dataclass
class Caption:
    """Субтитры одного человека у одной модели. Слово хранится как (текст, первый кадр, последний кадр)."""
    Start: int = 0
    Fixed: list = field(default_factory=list)
    Draft: list = field(default_factory=list)

    def Copy(self):
        return Caption(self.Start, list(self.Fixed), list(self.Draft))


def Passes(Frames):
    """Кадры, на которых заканчиваются проходы."""
    Ends = list(range(Step, Frames - Step // 2, Step))
    return Ends + [Frames]


def Align(Scores, Tokens):
    """Первый и последний кадр каждого слога на лучшем пути CTC."""
    Frames = len(Scores)
    Count = len(Tokens)
    if Count == 0 or Frames < Count:
        return [(0, 0)] * Count
    States = np.zeros(2 * Count + 1, dtype=int)
    States[1::2] = Tokens
    Emission = Scores[:, States]
    # Через пустой символ можно перескочить, если соседние слоги разные.
    Jump = np.zeros(len(States), dtype=bool)
    Jump[3::2] = States[3::2] != States[1:-2:2]
    Best = np.full(len(States), -np.inf)
    Best[:2] = Emission[0, :2]
    Back = np.zeros((Frames, len(States)), dtype=int)
    Index = np.arange(len(States))
    for T in range(1, Frames):
        Previous = np.full((3, len(States)), -np.inf)
        Previous[0] = Best
        Previous[1, 1:] = Best[:-1]
        Previous[2, 2:] = Best[:-2]
        Previous[2, ~Jump] = -np.inf
        Back[T] = Previous.argmax(axis=0)
        Best = Previous[Back[T], Index] + Emission[T]
    State = len(States) - 1
    if Best[-2] > Best[-1]:
        State = len(States) - 2
    Path = np.zeros(Frames, dtype=int)
    for T in range(Frames - 1, -1, -1):
        Path[T] = State
        State -= Back[T, State]
    Result = []
    for I in range(Count):
        Found = np.flatnonzero(Path == 2 * I + 1)
        if len(Found):
            Result.append((int(Found[0]), int(Found[-1]) + 1))
        else:
            Result.append((0, 0))
    return Result


def Equal(First, Second):
    return First.strip("'") == Second.strip("'")


def Fresh(Words, Fixed):
    """Слова после уже закреплённых. Окно начинается раньше, поэтому часть фразы модель читает повторно."""
    if not Fixed:
        return Words
    Text, _, End = Fixed[-1]
    I = 0
    while I < len(Words) and (Words[I][1] + Words[I][2]) / 2 <= End + 1:
        I += 1
    while I < len(Words) and Equal(Words[I][0], Text) and Words[I][1] - End < 5:
        I += 1
    return Words[I:]


def Agreed(Words, Draft):
    I = 0
    while I < min(len(Words), len(Draft)) and Equal(Words[I][0], Draft[I][0]):
        I += 1
    return I


def Cut(Line, End):
    """Новое начало окна. Режем в самой длинной паузе между закреплёнными словами."""
    Place = None
    Longer = -1
    for Left, Right in zip(Line.Fixed, Line.Fixed[1:]):
        Pause = Right[1] - Left[2]
        if Left[1] >= Line.Start and End - 170 <= Left[2] <= End - 50 and Pause > Longer:
            Longer = Pause
            Place = (Left[2] + Right[1]) // 2
    if Place is None:
        Waiting = Line.Draft and Line.Draft[0][1] <= End - Recent
        if not Waiting or End - Line.Start >= Longest:
            Place = End - Recent
    if Place is None:
        return Line.Start
    return max(Line.Start, Place)


def Update(Line, Words, End, Last):
    Words = Fresh(Words, Line.Fixed)
    if Last:
        Count = len(Words)
    else:
        Count = Agreed(Words, Line.Draft)
        if End - Line.Start >= Longest:
            while Count < len(Words) and Words[Count][2] < End - 75:
                Count += 1
    Line.Fixed = Line.Fixed + Words[:Count]
    Line.Draft = Words[Count:]
    if End - Line.Start > Window:
        Line.Start = Cut(Line, End)


def Pad(Values, Length):
    return F.pad(Values, (0, 0, 0, Length - Values.shape[1]))


class Models:
    """AVSRCocktail и она же с адаптерами VoxLens. Энкодер, декодер и правило поиска общие."""

    def __init__(self, Device=None):
        if Device is None:
            Device = "cpu"
            if torch.cuda.is_available():
                Device = "cuda"
        torch.set_num_threads(3)
        self.Device = Device
        self.Net = Speech(Device)
        self.Search = Decoder(self.Net)
        self.Camera = Mouth(Device)
        self.Module = Trained("VoxLens", Device)

    @torch.inference_mode()
    def Lips(self, Video):
        """Признаки губ для кадров 88 × 88. Каждый кадр видит два соседних с обеих сторон."""
        return np.stack([self.Camera.Read(Face) for Face in Video])

    def Encode(self, Name, Rows):
        Audio, Video, Lengths = Pack(Rows, self.Device)
        if Name == "base":
            States, Logits = self.Net.Forward(Audio, Video, Lengths)
        else:
            States, Logits = self.Module(self.Net, Audio, Video, Lengths)
        return States, Logits, Lengths

    def Words(self, Text, Scores, Start):
        """Слова ответа с кадрами. Время берётся из CTC, сам текст не меняется, кроме служебного знака <unk>."""
        Words = Text.replace("<unk>", " ").split()
        Tokens = []
        Owners = []
        for I, Word in enumerate(Words):
            for Token in self.Net.Unit.Tokens(Word):
                Tokens.append(Token)
                Owners.append(I)
        Spans = Align(Scores, Tokens)
        Result = []
        for I, Word in enumerate(Words):
            Frames = [Span for Span, Owner in zip(Spans, Owners) if Owner == I]
            Result.append((Word, Start + Frames[0][0], Start + Frames[-1][1]))
        return Result

    @torch.inference_mode()
    def Read(self, Rows):
        """Rows содержит (модель, признаки звука, признаки губ, первый кадр). Возвращает слова каждой строки."""
        Results = [None] * len(Rows)
        States = []
        Logits = []
        Lengths = []
        Order = []
        for Name in Names:
            Chosen = [I for I, Row in enumerate(Rows) if Row[0] == Name]
            if not Chosen:
                continue
            H, C, N = self.Encode(Name, [Rows[I][1:3] for I in Chosen])
            States.append(H)
            Logits.append(C)
            Lengths.append(N)
            Order += Chosen
        if not Order:
            return Results
        Size = max(H.shape[1] for H in States)
        States = torch.cat([Pad(H, Size) for H in States])
        Logits = torch.cat([Pad(C, Size) for C in Logits])
        Lengths = torch.cat(Lengths)
        Texts = self.Search.Decode(States, Logits, Lengths, 3, 0.1)
        Scores = Logits.float().log_softmax(-1).cpu().numpy()
        for I, Text, Score, Length in zip(Order, Texts, Scores, Lengths.tolist()):
            Results[I] = self.Words(Text, Score[:Length], Rows[I][3])
        return Results

    def Advance(self, Lines, Audio, Films, End, Last, Seen=None):
        """Один проход до кадра End. Lines[человек][модель] меняются на месте."""
        Rows = []
        Places = []
        for Face, Person in enumerate(Lines):
            for Name, Line in Person.items():
                if Seen is not None and not Seen[Face, max(0, End - Rate):End].any():
                    Line.Fixed = Line.Fixed + Line.Draft
                    Line.Draft = []
                    Line.Start = End
                    continue
                if End - Line.Start < 8:
                    continue
                Rows.append((Name, Audio[Line.Start:End], Films[Face][Line.Start:End], Line.Start))
                Places.append(Line)
        for Line, Words in zip(Places, self.Read(Rows)):
            Update(Line, Words, End, Last)
