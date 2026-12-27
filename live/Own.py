"""Подготовка своего видео: лица, область губ каждого лица и общая звуковая дорожка."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import secrets
import shutil

import av
import cv2
import numpy as np
import soundfile as sf
from scipy.ndimage import gaussian_filter1d
from scipy.signal import resample_poly

from voxlens.Tracking import Detect, Frames, ReadFace, Transforms, Voice

Rate = 25
Longest = 60
Formats = ("mp4", "matroska", "avi", "mpegts")
Largest = 500 * 2 ** 20
Most = 5
Every = 25
Side = 384


class Stopped(Exception):
    pass


def Overlap(First, Second):
    """Доля меньшей рамки, накрытая другой. Рамка задаётся центром и шириной лица."""
    Gap = max(abs(First[0] - Second[0]), abs(First[1] - Second[1]))
    return Gap < 0.6 * max(First[2], Second[2])


def Cuts(W, H):
    """Весь кадр и его части. Мелкие лица видны только на увеличенных частях."""
    Areas = [(0, 0, W, H)]
    Size = round(min(H, W) * 0.62)
    if W >= H:
        for X in np.linspace(0, W - Size, max(2, round(1.6 * W / Size))).astype(int):
            for Y in (0, H - Size):
                Areas.append((int(X), Y, Size, Size))
    else:
        for Y in np.linspace(0, H - Size, 4).astype(int):
            Areas.append(((W - Size) // 2, int(Y), Size, Size))
    return Areas


class Finder:
    """Ищет все лица раз в секунду."""

    def __init__(self):
        self.Reader = Detect(Most)
        self.Count = 0

    def Look(self, Image):
        H, W = Image.shape[:2]
        Found = []
        for X, Y, A, B in Cuts(W, H):
            Part = Image[Y:Y + B, X:X + A]
            Scale = 640 / max(A, B)
            Small = cv2.resize(Part, None, fx=Scale, fy=Scale, interpolation=cv2.INTER_AREA)
            self.Count += 100
            for Face in ReadFace(self.Reader, Small, self.Count):
                Low = Face[:, :2].min(axis=0) / Scale + [X, Y]
                High = Face[:, :2].max(axis=0) / Scale + [X, Y]
                Place = [*((Low + High) / 2), float(High[0] - Low[0])]
                if Place[2] >= 28 and not any(Overlap(Place, Old) for Old in Found):
                    Found.append(Place)
        return Found


class Follower:
    """Точки одного лица. Каждый кадр вырезается вокруг прошлого положения, поэтому лицо всегда крупное."""

    def __init__(self, Place, First):
        self.Reader = Detect(1)
        self.Place = Place
        self.First = First
        self.Lost = 0
        self.Points = {}
        self.Grays = {}
        self.Corner = {}

    def Read(self, Image, Number):
        X, Y, Size = self.Place
        Half = round(1.1 * Size)
        Left, Top = round(X) - Half, round(Y) - Half
        Padded = cv2.copyMakeBorder(Image[max(0, Top):max(0, Top + 2 * Half), max(0, Left):max(0, Left + 2 * Half)],
                                    max(0, -Top), max(0, Top + 2 * Half - Image.shape[0]),
                                    max(0, -Left), max(0, Left + 2 * Half - Image.shape[1]), cv2.BORDER_REPLICATE)
        Square = cv2.resize(Padded, (Side, Side), interpolation=cv2.INTER_LINEAR)
        Found = ReadFace(self.Reader, Square, Number)
        if not Found:
            self.Lost += 1
            return
        Face = Found[0] * (2 * Half / Side)
        Face[:, 0] += Left
        Face[:, 1] += Top
        Low, High = Face[:, :2].min(axis=0), Face[:, :2].max(axis=0)
        self.Lost = 0
        self.Place = [*((Low + High) / 2), float(High[0] - Low[0])]
        self.Points[Number] = Face
        self.Grays[Number] = cv2.cvtColor(Square, cv2.COLOR_RGB2GRAY)
        self.Corner[Number] = (Left, Top, 2 * Half / Side)

    def Lips(self, Count):
        """Область губ на всю длину видео. Там, где лица нет, остаются нули."""
        Result = np.zeros((Count, 88, 88), dtype=np.uint8)
        Seen = np.zeros(Count, dtype=bool)
        Numbers = np.array(sorted(self.Points))
        for Part in np.split(Numbers, np.flatnonzero(np.diff(Numbers) > 5) + 1):
            if len(Part) < 8:
                continue
            Local = []
            for I in Part:
                Left, Top, Scale = self.Corner[I]
                Face = self.Points[I].copy()
                Face[:, 0] = (Face[:, 0] - Left) / Scale
                Face[:, 1] = (Face[:, 1] - Top) / Scale
                Local.append(Face)
            Result[Part] = Follow([self.Grays[I] for I in Part], np.stack(Local),
                                  np.array([self.Corner[I] for I in Part]))
            Seen[Part] = True
        return Result, Seen


def Follow(Grays, Local, Corners):
    """Общая система координат для соседних кадров, чтобы сглаживание шло по движению лица, а не вырезки."""
    Whole = Local.copy()
    Whole[:, :, 0] = Local[:, :, 0] * Corners[:, 2, None] + Corners[:, 0, None]
    Whole[:, :, 1] = Local[:, :, 1] * Corners[:, 2, None] + Corners[:, 1, None]
    Result = []
    for Gray, Matrix, (Left, Top, Scale) in zip(Grays, Transforms(Whole), Corners):
        Inner = Matrix.copy()
        Inner[:, 2] += Matrix[:, :2] @ np.array([Left, Top], dtype=np.float32)
        Inner[:, :2] *= Scale
        Result.append(cv2.warpAffine(Gray, Inner, (88, 88), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE))
    return np.stack(Result)


class Task:
    def __init__(self, Folder, Name):
        self.Key = secrets.token_hex(8)
        self.Folder = Path(Folder) / self.Key
        self.Folder.mkdir()
        self.Source = self.Folder / "source"
        self.Name = Name
        self.State = "work"
        self.Message = "Читаю видео"
        self.Share = 0.
        self.Stop = False

    def Clear(self):
        shutil.rmtree(self.Folder, ignore_errors=True)

    def Run(self):
        try:
            self.Process()
            return True
        except Stopped:
            self.State = "stopped"
        except ValueError as Problem:
            self.State = "failed"
            self.Message = str(Problem)
        except (av.FFmpegError, OSError, RuntimeError, MemoryError):
            self.State = "failed"
            self.Message = "Не удалось прочитать это видео. Попробуйте MP4 с кодеком H.264."
        self.Clear()
        return False

    def Check(self):
        """Длина видео в кадрах при 25 кадрах в секунду."""
        try:
            File = av.open(str(self.Source), options={"protocol_whitelist": "file", "enable_drefs": "0"})
        except av.FFmpegError as Problem:
            raise ValueError("Это не видео. Подойдут MP4, MOV, MKV и WebM.") from Problem
        try:
            if not any(Name in File.format.name for Name in Formats):
                raise ValueError("Это не видео. Подойдут MP4, MOV, MKV и WebM.")
            if not File.streams.video:
                raise ValueError("В файле нет видеодорожки.")
            if not File.streams.audio:
                raise ValueError("В видео нет звука, а субтитры строятся по звуку и губам вместе.")
            Track = File.streams.video[0]
            Seconds = None
            if Track.duration is not None:
                Seconds = float(Track.duration * Track.time_base)
            elif File.duration is not None:
                Seconds = File.duration / 1_000_000
        finally:
            File.close()
        if Seconds is not None and Seconds < 1:
            raise ValueError("Видео короче секунды.")
        if Seconds is None:
            return Longest * Rate
        return min(Longest * Rate, int(Seconds * Rate))

    def Process(self):
        from live.Make import Movie
        from voxlens.Tracking import Asset
        if not Asset.is_file():
            raise ValueError("Для поиска лиц нужен файл models/face/face_landmarker.task. Ссылка есть в VoxDemo.ipynb.")
        Expected = self.Check()
        self.Message = "Ищу лица"
        Search = Finder()
        People = []
        Reader = Frames(self.Source, Duration=Expected / Rate, Limit=1920)
        Image = next(Reader, None)
        if Image is None:
            raise ValueError("Не удалось прочитать кадры видео.")
        Size = (Image.shape[1], Image.shape[0])
        Video = Movie(self.Folder / "clear.mp4", Size, {"crf": "19", "preset": "veryfast", "g": "25", "threads": "4"})
        Number = 0
        try:
            # Пока ищем лица на одном кадре, он записывается в новое видео, а следующий уже читается.
            with ThreadPoolExecutor(2 * Most + 2) as Pool:
                while Image is not None:
                    Coming = Pool.submit(next, Reader, None)
                    Written = Pool.submit(Video.Add, Image)
                    if Number % Every == 0:
                        for Place in Search.Look(Image):
                            Known = any(Overlap(Place, Person.Place) for Person in People if Person.Lost < 50)
                            if not Known and len(People) < 3 * Most:
                                People.append(Follower(Place, Number))
                    Live = [Person for Person in People if Person.Lost < 50]
                    list(Pool.map(Follower.Read, Live, [Image] * len(Live), [Number] * len(Live)))
                    Written.result()
                    Image = Coming.result()
                    Number += 1
                    self.Share = min(1., Number / Expected)
                    if self.Stop:
                        raise Stopped
        finally:
            # Пока файлы открыты, Windows не даст удалить папку после отмены.
            Reader.close()
            Video.Close()
        self.Save(People, Number, Size)

    def Save(self, People, Count, Size):
        Steady = [Person for Person in People if len(Person.Points) >= 25]
        Steady.sort(key=Presence, reverse=True)
        Chosen = sorted(Steady[:Most], key=Horizontal)
        if not Chosen:
            raise ValueError("Лица не найдены. Нужны лица в кадре и видимые губы.")
        self.Message = "Готовлю звук"
        Sound = Voice(self.Source, 0, Count / Rate)
        if Sound is None or not np.any(Sound):
            raise ValueError("В видео нет звука, а субтитры строятся по звуку и губам вместе.")
        sf.write(self.Folder / "voice1.wav", Sound, 48000, subtype="PCM_16")
        Short = resample_poly(Sound.astype(np.float32), 1, 3)[:Count * 640]
        np.save(self.Folder / "voices.npy", np.clip(np.rint(Short), -32767, 32767).astype(np.int16)[None])
        Films = []
        Marks = []
        Boxes = []
        for Person in Chosen:
            Film, Seen = Person.Lips(Count)
            Films.append(Film)
            Marks.append(Seen)
            Boxes.append(Border(Person, Count, Size))
        np.save(self.Folder / "lips.npy", np.stack(Films)[None])
        np.save(self.Folder / "seen.npy", np.stack(Marks))
        Info = dict(id=self.Key, title=self.Name, frames=Count, width=Size[0], height=Size[1], select=0,
                    levels=[0], squeezed=False, own=True, boxes=Boxes)
        (self.Folder / "scene.json").write_text(json.dumps(Info, ensure_ascii=False), encoding="utf-8")
        self.Source.unlink()


def Presence(Person):
    return len(Person.Points)


def Horizontal(Person):
    return float(np.median([Face[1, 0] for Face in Person.Points.values()]))


def Border(Person, Count, Size):
    """Рамка в долях кадра. Когда лица нет, вместо рамки null."""
    Result = [None] * Count
    Numbers = np.array(sorted(Person.Points))
    for Part in np.split(Numbers, np.flatnonzero(np.diff(Numbers) > 5) + 1):
        Low = np.stack([Person.Points[I][:, :2].min(axis=0) for I in Part])
        High = np.stack([Person.Points[I][:, :2].max(axis=0) for I in Part])
        Middle = gaussian_filter1d((Low + High) / 2, 3, axis=0, mode="nearest")
        Wide = gaussian_filter1d(High - Low, 12, axis=0, mode="nearest") * [1.42, 1.34]
        Middle[:, 1] -= 0.05 * Wide[:, 1]
        Values = np.concatenate([(Middle - Wide / 2) / Size, Wide / Size], axis=1).round(4)
        for I in range(int(Part[0]), int(Part[-1]) + 1):
            Result[I] = Values[min(np.searchsorted(Part, I), len(Part) - 1)].tolist()
    return Result
