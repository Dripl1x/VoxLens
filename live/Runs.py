"""Расчёт субтитров для сцены.

Модель на каждом проходе видит только то, что уже прозвучало к этому моменту при текущих ползунках.
Одинаковые настройки дают одинаковый ответ, поэтому готовые проходы запоминаются.
"""
from pathlib import Path
from threading import Lock
from time import perf_counter
import json

import numpy as np

from voxlens.Signals import Banks
from live.Stream import Ahead, Caption, Names, Passes, Rate
from live.Words import Line

Sample = 640
Room = 6000


class Scene:
    """Голоса, губы и описание одной сцены. Для своего видео голос один, общий."""

    def __init__(self, Folder):
        self.Folder = Path(Folder)
        self.Info = json.loads((self.Folder / "scene.json").read_text(encoding="utf-8"))
        self.Frames = self.Info["frames"]
        self.Voices = np.load(self.Folder / "voices.npy").astype(np.float32) / 32767
        self.Lips = np.load(self.Folder / "lips.npy")
        self.People = self.Lips.shape[1]
        self.Seen = None
        if (self.Folder / "seen.npy").is_file():
            self.Seen = np.load(self.Folder / "seen.npy")
        self.Films = None

    def Sound(self, Changes):
        """Общая дорожка с учётом ползунков. Новая громкость включается за 20 мс, как в проигрывателе."""
        Mix = np.zeros(self.Frames * Sample, dtype=np.float32)
        Points = [Change["frame"] * Sample for Change in Changes]
        for I, Voice in enumerate(self.Voices):
            Values = [10 ** (Change["levels"][I] / 20) for Change in Changes]
            Times = [0.]
            Gains = [Values[0]]
            for Point, Old, New in zip(Points[1:], Values, Values[1:]):
                Times += [Point, Point + 320]
                Gains += [Old, New]
            Mix += Voice * np.interp(np.arange(len(Mix)), Times, Gains).astype(np.float32)
        return Mix

    def Film(self, Models, Changes):
        """Признаки губ. После переключения качества берутся кадры из сжатого видео."""
        if self.Films is None:
            self.Films = [Models.Lips(Version) for Version in self.Lips]
            self.Lips = None
        Weak = np.zeros(self.Frames, dtype=bool)
        for Change in Changes:
            Weak[Change["frame"]:] = Change["squeezed"]
        if len(self.Films) == 1 or not Weak.any():
            return self.Films[0]
        return np.where(Weak[None, :, None], self.Films[1], self.Films[0])


class Runner:
    def __init__(self):
        self.Models = None
        self.Busy = Lock()
        self.Turns = {}
        self.Store = {}

    def Load(self):
        """Веса и один пробный проход, чтобы первый настоящий не ждал видеокарту."""
        from live.Stream import Models
        Ready = Models()
        Blank = [{Name: Caption() for Name in Names} for _ in range(5)]
        Audio = np.zeros((100, 104), dtype=np.float32)
        Ready.Advance(Blank, Audio, np.zeros((5, 100, 512), dtype=np.float32), 100, False)
        self.Models = Ready

    def Next(self, Page):
        """Новый запрос со страницы отменяет её предыдущий запрос."""
        self.Turns[Page] = self.Turns.get(Page, 0) + 1
        return self.Turns[Page]

    def Follow(self, Scene, Changes, Page, Turn):
        """Проходы по порядку. Каждый ответ содержит время, когда он появился бы в прямом эфире:
        проход начинается, когда прозвучали его кадры и закончился предыдущий."""
        Moment = 0.
        Audio = None
        Films = None
        Lines = [{Name: Caption() for Name in Names} for _ in range(Scene.People)]
        for End in Passes(Scene.Frames):
            Used = tuple((Change["frame"], tuple(Change["levels"]), Change["squeezed"])
                         for Change in Changes if Change["frame"] < End)
            Place = (Scene.Info["id"], End, Used)
            State = self.Store.get(Place)
            if State is None:
                with self.Busy:
                    if Turn != self.Turns[Page]:
                        return
                    if Audio is None:
                        Audio = Banks(Scene.Sound(Changes))
                        Films = Scene.Film(self.Models, Changes)
                    Lines = [{Name: Item.Copy() for Name, Item in Person.items()} for Person in Lines]
                    Begin = perf_counter()
                    self.Models.Advance(Lines, Audio, Films, End, End == Scene.Frames, Scene.Seen)
                    Spent = perf_counter() - Begin
                if len(self.Store) > Room:
                    self.Store.clear()
                State = (Lines, Spent)
                self.Store[Place] = State
            Lines, Spent = State
            if Turn != self.Turns[Page]:
                return
            Moment = max(Moment, (End + Ahead) / Rate) + Spent
            yield Answer(Lines, End, Moment)


def Answer(Lines, End, Moment):
    People = []
    for Person in Lines:
        Row = {}
        for Name in Names:
            Row[Name] = dict(words=Line(Person[Name].Fixed), draft=Line(Person[Name].Draft))
        People.append(Row)
    return dict(end=End, at=round(Moment, 3), people=People)
