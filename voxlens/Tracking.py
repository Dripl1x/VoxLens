"""Координаты лица и стабилизация области рта для записей с частотой 25 кадров в секунду."""

import av
import cv2
import mediapipe as mp
import numpy as np
from scipy.ndimage import gaussian_filter1d
from pathlib import Path

Root = Path(__file__).resolve().parents[1]

Vision = mp.tasks.vision
Asset = Root / "models" / "face" / "face_landmarker.task"
# Центры глаз, носа и рта, рассчитанные по 20words_mean_face из Auto-AVSR.
Template = np.array([[102.073943, 94.272304], [156.361305, 93.578156],
                     [129.003738, 135.903430], [129.313373, 157.822996]], np.float32)
Outer = [61, 40, 37, 0, 267, 270, 291, 321, 314, 17, 84, 91]
Eyes = [[33, 133, 159, 145], [362, 263, 386, 374]]

def Frames(File, Start = 0., Duration = None, Rectangle = None, Limit = 1920):
    Video = av.open(str(File))
    try:
        Stream = Video.streams.video[0]
        Stream.codec_context.thread_count = 3
        Origin = Stream.start_time or 0
        if Start > 0:
            Video.seek(Origin + int(Start / Stream.time_base), stream = Stream)
        Rate = float(Stream.average_rate or 25)
        Step = 0.5 / Rate
        Number = 0
        for Frame in Video.decode(video = 0):
            Now = float((Frame.pts - Origin) * Stream.time_base)
            if Now + Step + 1e-6 < Start + Number / 25:
                continue
            if Rectangle is not None:
                X, Y, W, H = Rectangle
                RGB = Frame.to_ndarray(format = "rgb24")[Y:Y + H, X:X + W]
            else:
                Ratio = min(1, Limit / max(Frame.width, Frame.height))
                W, H = [2 * int(Size * Ratio / 2) for Size in (Frame.width, Frame.height)]
                RGB = Frame.reformat(width = W, height = H, format = "rgb24").to_ndarray()
            while Start + Number / 25 <= Now + Step + 1e-6:
                if Duration is not None and Number >= round(Duration * 25):
                    return
                yield np.ascontiguousarray(RGB)
                Number += 1
    finally:
        Video.close()

def Detect(Count):
    Config = Vision.FaceLandmarkerOptions(
        base_options = mp.tasks.BaseOptions(model_asset_path = str(Asset)),
        running_mode = Vision.RunningMode.VIDEO, num_faces = Count,
        min_face_detection_confidence = 0.45, min_face_presence_confidence = 0.45,
        min_tracking_confidence = 0.5)
    return Vision.FaceLandmarker.create_from_options(Config)

def ReadFace(Tracker, RGB, Number):
    H, W = RGB.shape[:2]
    Image = mp.Image(image_format = mp.ImageFormat.SRGB, data = np.ascontiguousarray(RGB))
    Detection = Tracker.detect_for_video(Image, Number * 40)
    return [np.array([[P.x * W, P.y * H, P.z * W] for P in Face], dtype = np.float32)
            for Face in Detection.face_landmarks]

def Complete(Landmarks):
    Data = np.copy(Landmarks)
    Found = np.isfinite(Data[:, 1, 0])
    Indices = np.flatnonzero(Found)
    if not len(Indices):
        raise ValueError("Лицо не найдено")
    Missing = np.flatnonzero(~Found)
    if len(Missing):
        Right = np.searchsorted(Indices, Missing)
        End = Indices[np.minimum(Right, len(Indices) - 1)]
        Start = Indices[np.maximum(Right - 1, 0)]
        Weight = ((Missing - Start) / np.maximum(End - Start, 1))[:, None, None]
        Data[Missing] = Data[Start] + Weight * (Data[End] - Data[Start])
    return Data

def Centers(Data):
    Left, Right = [Data[:, Ids, :2].mean(1) for Ids in Eyes]
    Nose = Data[:, 1, :2]
    Lips = Data[:, Outer, :2].mean(1)
    return np.stack([Left, Right, Nose, Lips], axis = 1)

def Transforms(Positions, Scale = 1., Down = 0.):
    Points = Centers(Complete(Positions))
    Smooth = gaussian_filter1d(Points, 2.3, axis = 0, mode = "nearest")
    Shift = gaussian_filter1d(Points.mean(1) - Smooth.mean(1), 0.65, axis = 0, mode = "nearest")
    Smooth += Shift[:, None]
    Source = Smooth - Smooth.mean(1, keepdims = True)
    Target = (Template - Template.mean(0)) * Scale
    Den = np.maximum(np.sum(Source ** 2, axis = (1, 2)), 1e-4)
    A = np.sum(Source * Target, axis = (1, 2)) / Den
    B = np.sum(Source[:, :, 0] * Target[:, 1] - Source[:, :, 1] * Target[:, 0], axis = 1) / Den
    M = np.stack([A, -B, B, A], axis = 1).reshape(-1, 2, 2)
    C = np.array([43.5, 43.5 - Down]) - (M @ Smooth[:, 3, :, None])[:, :, 0]
    return np.concatenate([M, C[:, :, None]], 2).astype(np.float32)

def Patches(Images, Positions, Scale = 1., Down = 0.):
    Matrices = Transforms(Positions, Scale, Down)
    return np.stack([cv2.warpAffine(X, M, (88, 88), flags = cv2.INTER_LINEAR,
                                    borderMode = cv2.BORDER_REPLICATE) for X, M in zip(Images, Matrices)])

def Voice(Path, Start, End, Rate = 48000):
    Container = av.open(str(Path))
    try:
        if not Container.streams.audio:
            return None
        Stream = Container.streams.audio[0]
        Origin = (Container.streams.video[0].start_time or 0) * Container.streams.video[0].time_base
        At = float(Origin) + Start
        if Start >= 1:
            Container.seek(int((At - 1.) / Stream.time_base), stream = Stream)
        Values = np.zeros(round((End - Start) * Rate), dtype = np.int16)
        Resampler = av.AudioResampler(format = "s16", layout = "mono", rate = Rate)
        def Fill(Part):
            I = round((Part.time - At) * Rate)
            Samples = Part.to_ndarray().ravel()
            L, R = max(0, I), min(len(Values), I + len(Samples))
            if L < R:
                Values[L:R] = Samples[L - I:R - I]
        for Frame in Container.decode(audio = 0):
            if Frame.time > At + End - Start + 0.15:
                break
            for Part in Resampler.resample(Frame):
                Fill(Part)
        for Piece in Resampler.resample(None):
            Fill(Piece)
        return Values
    finally:
        Container.close()
