"""Сборка сцен из отдельных студийных записей.

Каждого человека снимали отдельно, со своим микрофоном. Ставим людей рядом в один кадр, складываем
голоса в одну дорожку и сохраняем для модели область губ каждого лица. Вторая версия кадра сжата,
как при плохой связи, и лица в ней ищутся заново уже по испорченной картинке.
"""
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path
import argparse
import json

import av
import cv2
import numpy as np
import soundfile as sf
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, resample_poly, sosfiltfilt

from voxlens.Tracking import Complete, Detect, Frames, Patches, ReadFace

Here = Path(__file__).resolve().parent
Data = Here.parent / "data" / "roundtable"
Places = Here / "scenes"
Rate = 25
Width, Height = 2560, 800
Tiles = {5: 768, 4: 940, 3: 990, 2: 990}
Side = 720
Loud = 0.06


def Find(Name, Suffix):
    Files = list(Data.glob(f"*/{Name}{Suffix}"))
    if len(Files) != 1:
        raise FileNotFoundError(f"Нет записи {Name}{Suffix} в data/roundtable")
    return Files[0]


def Points(Images):
    """Точки лица на каждом кадре, в пикселях исходного изображения."""
    Reader = Detect(1)
    Result = []
    try:
        for I, Image in enumerate(Images):
            Size = Image.shape[1]
            Square = cv2.resize(Image[:Size], (Side, Side), interpolation=cv2.INTER_AREA)
            Found = ReadFace(Reader, Square, I)
            if Found:
                Result.append(Found[0] * (Size / Side))
            else:
                Result.append(np.full((478, 3), np.nan, dtype=np.float32))
    finally:
        Reader.close()
    return np.stack(Result)


def Study(Person, Count):
    """Лицо и область губ в исходном разрешении."""
    Grays = []

    def Square():
        for Image in Frames(Find(Person["file"], ".mp4"), Person["start"], Count / Rate, (0, 0, 1080, 1080)):
            Grays.append(cv2.cvtColor(Image, cv2.COLOR_RGB2GRAY))
            yield Image

    Face = Points(Square())
    if len(Face) != Count:
        raise ValueError(f"В записи {Person['file']} меньше кадров, чем нужно сцене")
    return Face, Patches(Grays, Face)


def Edge(Strip):
    """Цвет фона у края по строкам. Рука, попавшая в край, заменяется фоном над ней."""
    Color = np.median(Strip, axis=1)
    Clean = np.median(Color[:len(Color) // 3], axis=0)
    Foreign = np.abs(Color - Clean).max(axis=1) > 30
    Color[Foreign] = Clean
    return gaussian_filter1d(Color, 9, axis=0, mode="nearest")


class Tile:
    """Место одного человека в общем кадре."""

    def __init__(self, Person, Face, People, Index):
        Middle = np.nanmedian((Face[:, :, :2].min(axis=1) + Face[:, :, :2].max(axis=1)) / 2, axis=0)
        self.Wide = Tiles[People]
        self.Tall = round(self.Wide * People * Height / Width)
        self.Scale = Width / (self.Wide * People)
        self.Extra = min(64, (1080 - self.Wide) // 2)
        Left = np.clip(Middle[0] - self.Wide / 2, self.Extra, 1080 - self.Wide - self.Extra)
        self.X = int(Left)
        self.Y = int(max(0, Middle[1] - 0.37 * self.Tall))
        self.Person = Person
        self.First = Index == 0
        self.Final = Index == People - 1
        self.Index = Index
        self.Size = (round((self.Wide + 2 * self.Extra) * self.Scale), Height)
        self.Left = round((self.Wide * Index - self.Extra) * self.Scale)

    def Images(self, Count):
        Box = (self.X - self.Extra, self.Y, self.Wide + 2 * self.Extra, self.Tall)
        for Image in Frames(Find(self.Person["file"], ".mp4"), self.Person["start"], Count / Rate, Box):
            yield cv2.resize(Image, self.Size, interpolation=cv2.INTER_AREA).astype(np.float32)

    def Learn(self):
        """Фон у левого и правого края по среднему кадру."""
        Some = [Image for I, Image in enumerate(self.Images(8 * Rate)) if I % 10 == 0]
        Usual = np.median(np.stack(Some), axis=0)
        self.Sides = Edge(Usual[:, :14]), Edge(Usual[:, -14:])
        return (self.Sides[0] + self.Sides[1]) / 2

    def Level(self, Goal):
        """Поправка яркости, после которой фон у всех одинаковый, и веса для плавного стыка."""
        X = np.linspace(0, 1, self.Size[0], dtype=np.float32)[None, :, None]
        Back = self.Sides[0][:, None] * (1 - X) + self.Sides[1][:, None] * X
        self.Gain = np.clip(Goal[:, None] / Back, 0.7, 1.45).astype(np.float32)
        Overlap = 2 * round(self.Extra * self.Scale)
        Weight = np.ones(self.Size[0], dtype=np.float32)
        Ramp = (np.arange(Overlap, dtype=np.float32) + 0.5) / max(1, Overlap)
        Ramp = Ramp * Ramp * (3 - 2 * Ramp)
        if not self.First:
            Weight[:Overlap] = Ramp
        if not self.Final:
            Weight[-Overlap:] = Ramp[::-1]
        self.Weight = np.repeat(np.repeat(Weight[None, :, None], Height, axis=0), 3, axis=2)
        self.Gain *= self.Weight

    def Put(self, Canvas, Image):
        Begin = max(0, self.Left)
        End = min(Width, self.Left + self.Size[0])
        Part = slice(Begin - self.Left, End - self.Left)
        Canvas[:, Begin:End] += Image[:, Part] * self.Gain[:, Part]

    def Move(self, Values):
        """Из координат записи в координаты общего кадра."""
        X = (Values[..., 0] - self.X + self.Wide * self.Index) * self.Scale
        Y = (Values[..., 1] - self.Y) * self.Scale
        return np.stack([X, Y], axis=-1)


class Movie:
    """Немое видео H.264 с постоянной частотой 25 кадров в секунду."""

    def __init__(self, Path, Size, Options):
        self.File = av.open(str(Path), "w", options={"movflags": "+faststart"})
        self.Stream = self.File.add_stream("libx264", rate=Rate)
        Coder = self.Stream.codec_context
        Coder.width, Coder.height = Size
        Coder.pix_fmt = "yuv420p"
        Coder.time_base = Fraction(1, Rate)
        Coder.options = Options
        self.Count = 0

    def Add(self, Image):
        Frame = av.VideoFrame.from_ndarray(Image, format="rgb24")
        Frame.pts = self.Count
        self.Count += 1
        for Packet in self.Stream.encode(Frame):
            self.File.mux(Packet)

    def Close(self):
        for Packet in self.Stream.encode():
            self.File.mux(Packet)
        self.File.close()


def Held(Count, Share, Seed):
    """Номера показанных кадров при потерях: пропавший кадр повторяет предыдущий."""
    Random = np.random.default_rng(Seed)
    Shown = np.arange(Count)
    Lost = 0
    while Lost < Share * Count:
        Begin = int(Random.integers(2, Count - 8))
        Length = int(Random.integers(2, 6))
        Shown[Begin:Begin + Length] = Shown[Begin - 1]
        Lost += Length
    return np.maximum.accumulate(np.minimum(Shown, np.arange(Count)))


def Picture(Tiled, Folder, Count):
    """Общий кадр в хорошем качестве."""
    Goal = np.mean([Item.Learn() for Item in Tiled], axis=0)
    for Item in Tiled:
        Item.Level(Goal)
    Video = Movie(Folder / "clear.mp4", (Width, Height), {"crf": "18", "preset": "slow", "g": "25", "threads": "4"})
    for Group in zip(*[Item.Images(Count) for Item in Tiled]):
        Canvas = np.zeros((Height, Width, 3), dtype=np.float32)
        for Item, Image in zip(Tiled, Group):
            Item.Put(Canvas, Image)
        Whole = np.clip(Canvas + 0.5, 0, 255).astype(np.uint8)
        if Video.Count == 0:
            Poster = cv2.resize(Whole, (1280, 400), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(Folder / "poster.jpg"), Poster[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 86])
        Video.Add(Whole)
    Video.Close()
    if Video.Count != Count:
        raise ValueError("Изменилось число кадров")


def Worse(Settings, Folder, Count):
    """Тот же кадр после плохой связи: меньше размер, сильное сжатие, часть кадров не дошла."""
    Size = tuple(Settings["size"])
    Images = [cv2.resize(Image, Size, interpolation=cv2.INTER_AREA) for Image in Frames(Folder / "clear.mp4", Limit=Width)]
    Options = {"crf": str(Settings["crf"]), "preset": "veryfast", "tune": "zerolatency", "g": "50"}
    Video = Movie(Folder / "weak.mp4", Size, Options)
    for I in Held(Count, Settings["lost"], 5):
        Video.Add(Images[I])
    Video.Close()


def Damaged(People, Index, Folder):
    """Губы по сжатому кадру. Кусок с человеком увеличиваем до размера исходной записи и ищем лицо заново."""
    Wide = Tiles[People]
    Tall = round(Wide * People * Height / Width)
    Grays = []

    def Cuts():
        for Image in Frames(Folder / "weak.mp4"):
            Left = round(Image.shape[1] * Index / People)
            Right = round(Image.shape[1] * (Index + 1) / People)
            Large = cv2.resize(Image[:, Left:Right], (Wide, Tall), interpolation=cv2.INTER_CUBIC)
            Square = np.zeros((Wide, Wide, 3), dtype=np.uint8)
            Square[:min(Wide, Tall)] = Large[:Wide]
            Grays.append(cv2.cvtColor(Square, cv2.COLOR_RGB2GRAY))
            yield Square

    Face = Points(Cuts())
    return Patches(Grays, Face), int(np.isfinite(Face[:, 1, 0]).sum())


def Loudness(Sound):
    """Средняя громкость речи без пауз."""
    Parts = Sound[:len(Sound) // 960 * 960].reshape(-1, 960)
    Power = np.mean(Parts ** 2, axis=1)
    return float(np.sqrt(np.mean(Power[Power > 0.1 * np.quantile(Power, 0.95)])))


def Voice(Person, Count):
    """Дорожка с отдельного микрофона от from до till. Громкость речи у всех одинаковая."""
    Sound, Hz = sf.read(Find(Person["file"], ".wav"), dtype="float32")
    if Hz != 48000 or Sound.ndim != 1:
        raise ValueError("Ожидалась монофоническая запись 48 кГц")
    Begin = round(Person["start"] * Hz)
    Around = np.pad(Sound, (Hz, Hz))[Begin:Begin + Count * 1920 + 2 * Hz]
    Clean = sosfiltfilt(butter(2, 70, "highpass", fs=Hz, output="sos"), Around)[Hz:Hz + Count * 1920]
    First = round((Person["from"] - Person["start"]) * Hz)
    Last = min(len(Clean), round((Person["till"] - Person["start"]) * Hz))
    Part = Clean[First:Last]
    Part = (Part * Loud / Loudness(Part)).astype(np.float32)
    Fade = np.linspace(0, 1, 2400, dtype=np.float32)
    Part[:2400] *= Fade
    Part[-2400:] *= Fade[::-1]
    return np.pad(Part, (First, len(Clean) - Last))


def Settings(Scene):
    """Что показать при открытии сцены."""
    return {Name: Scene[Name] for Name in ["id", "title", "select", "levels", "squeezed"]}


def Original(Scene):
    """Описание сцены и время каждого слова оригинала. Текст задан в Scenes.json, модель только находит ему место."""
    from voxlens.Signals import Banks
    from live.Stream import Models
    from live.Words import Line
    Folder = Places / Scene["id"]
    Path = Folder / "scene.json"
    Info = json.loads(Path.read_text(encoding="utf-8"))
    Info.update(Settings(Scene))
    Voices = np.load(Folder / "voices.npy").astype(np.float32) / 32767
    Lips = np.load(Folder / "lips.npy", mmap_mode="r")[0]
    Net = Models()
    Info["words"] = []
    for Person, Sound, Film in zip(Scene["people"], Voices, Net.Lips(Lips)):
        _, Logits, Lengths = Net.Encode("base", [(Banks(Sound), Film)])
        Scores = Logits[0, :Lengths[0]].float().log_softmax(-1).cpu().numpy()
        Info["words"].append(Line(Net.Words(Person["text"], Scores, 0)))
    Path.write_text(json.dumps(Info, ensure_ascii=False), encoding="utf-8")
    print(f"{Scene['title']}: слов в оригинале {[len(Words) for Words in Info['words']]}", flush=True)


def Frame(Tiled, Faces):
    """Рамки лиц в долях общего кадра, сглаженные по времени."""
    Result = []
    for Item, Face in zip(Tiled, Faces):
        Moved = Item.Move(Complete(Face)[:, :, :2])
        Low = Moved.min(axis=1)
        High = Moved.max(axis=1)
        Middle = gaussian_filter1d((Low + High) / 2, 3, axis=0, mode="nearest")
        Size = np.median(High - Low, axis=0) * np.array([1.42, 1.34])
        Middle[:, 1] -= 0.05 * Size[1]
        Corner = (Middle - Size / 2) / [Width, Height]
        Share = np.repeat((Size / [Width, Height])[None], len(Corner), axis=0)
        Result.append(np.concatenate([Corner, Share], axis=1).round(4).tolist())
    return Result


def Build(Scene):
    Folder = Places / Scene["id"]
    Folder.mkdir(parents=True, exist_ok=True)
    Count = round(Scene["seconds"] * Rate)
    People = Scene["people"]
    with ThreadPoolExecutor(2) as Pool:
        Found = list(Pool.map(Study, People, [Count] * len(People)))
    Faces = [Face for Face, _ in Found]
    Tiled = [Tile(Person, Face, len(People), I) for I, (Person, Face) in enumerate(zip(People, Faces))]
    Picture(Tiled, Folder, Count)
    np.save(Folder / "lips.npy", np.stack([[Lips for _, Lips in Found]] * 2))
    Info = dict(**Settings(Scene), frames=Count, width=Width, height=Height, boxes=Frame(Tiled, Faces))
    (Folder / "scene.json").write_text(json.dumps(Info), encoding="utf-8")
    print(f"{Scene['title']}: {Count} кадров, {len(People)} человек", flush=True)


def Record(Scene):
    """Дорожка каждого человека: 48 кГц для проигрывателя и 16 кГц для модели."""
    Folder = Places / Scene["id"]
    Count = round(Scene["seconds"] * Rate)
    Sounds = [Voice(Person, Count) for Person in Scene["people"]]
    Peak = float(np.abs(np.sum(Sounds, axis=0)).max())
    Scale = min(1., 0.95 / max(Peak, max(float(np.abs(Sound).max()) for Sound in Sounds)))
    for I, Sound in enumerate(Sounds):
        sf.write(Folder / f"voice{I + 1}.wav", Sound * Scale, 48000, subtype="PCM_16")
    Short = [resample_poly(Sound * Scale, 1, 3)[:Count * 640] for Sound in Sounds]
    np.save(Folder / "voices.npy", np.rint(np.stack(Short) * 32767).astype(np.int16))


def Spoil(Scene):
    """Сжатая версия готовой сцены и губы, найденные уже по ней."""
    Folder = Places / Scene["id"]
    Lips = np.load(Folder / "lips.npy")
    People, Count = Lips.shape[1:3]
    Worse(Scene["weak"], Folder, Count)
    for I in range(People):
        Lips[1, I], Found = Damaged(People, I, Folder)
        print(f"  {I + 1}: в сжатом видео лицо найдено на {Found} из {Count} кадров", flush=True)
    np.save(Folder / "lips.npy", Lips)


if __name__ == "__main__":
    Options = argparse.ArgumentParser(description="Собрать сцены демонстратора из data/roundtable")
    Options.add_argument("scenes", nargs="*", help="Какие сцены собрать, без аргументов собираются все")
    Options.add_argument("--only", choices=["sound", "weak"], help="Обновить только звук с текстом или только сжатую версию")
    Chosen = Options.parse_args()
    cv2.setNumThreads(3)
    for Scene in json.loads((Here / "Scenes.json").read_text(encoding="utf-8")):
        if Chosen.scenes and Scene["id"] not in Chosen.scenes:
            continue
        if Chosen.only is None:
            Build(Scene)
        if Chosen.only != "weak":
            Record(Scene)
        if Chosen.only != "sound":
            Spoil(Scene)
        Original(Scene)
