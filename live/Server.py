"""Локальный сервер демонстратора. Всё считается на этом компьютере, наружу ничего не отправляется."""
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Thread
import asyncio
import json
import shutil
import tempfile

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from live.Own import Task, Largest
from live.Runs import Runner, Scene

Here = Path(__file__).resolve().parent
Media = {"clear.mp4": "video/mp4", "weak.mp4": "video/mp4", "poster.jpg": "image/jpeg"}
Rules = ("default-src 'self'; media-src 'self' blob:; img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; "
         "object-src 'none'; frame-ancestors 'none'; base-uri 'none'")
State = {"model": "loading", "message": ""}
Work = Runner()
Scenes = {}
Tasks = {}


def Reason(Problem):
    """Понятная причина вместо сообщения PyTorch."""
    Text = str(Problem)
    if "out of memory" in Text:
        return "Не хватает видеопамяти. Закройте ноутбуки и программы, которые её занимают."
    if "CUDA" in Text or "NVIDIA" in Text:
        return "Видеокарта недоступна."
    return Text.splitlines()[0]


def Prepare():
    try:
        Work.Load()
        State["model"] = "ready"
    except Exception as Problem:
        State["model"] = "failed"
        State["message"] = f"Модель не загрузилась. {Reason(Problem)}"
        print(f"Модель не загрузилась: {Problem}", flush=True)


def Quiet(Loop, Context):
    """Браузер при перемотке обрывает загрузку видео, писать об этом в консоль незачем."""
    if not isinstance(Context.get("exception"), ConnectionError):
        Loop.default_exception_handler(Context)


@asynccontextmanager
async def Life(Site):
    asyncio.get_running_loop().set_exception_handler(Quiet)
    Scenes.clear()
    Tasks.clear()
    for Item in json.loads((Here / "Scenes.json").read_text(encoding="utf-8")):
        Folder = Here / "scenes" / Item["id"]
        Files = ["clear.mp4", "weak.mp4", "voices.npy", "lips.npy", "scene.json", "poster.jpg"]
        Files.extend(f"voice{I + 1}.wav" for I in range(len(Item["people"])))
        if all((Folder / File).is_file() for File in Files):
            Clip = Scene(Folder)
            if "words" in Clip.Info:
                Scenes[Item["id"]] = Clip
    Site.state.Folder = Path(tempfile.mkdtemp(prefix="voxlens-live-"))
    Thread(target=Prepare, daemon=True).start()
    yield
    for Item in Tasks.values():
        Item.Stop = True
    shutil.rmtree(Site.state.Folder, ignore_errors=True)


Site = FastAPI(title="VoxLens", lifespan=Life, docs_url=None, redoc_url=None, openapi_url=None)
Site.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])


@Site.middleware("http")
async def Guard(Query: Request, Next):
    Origin = Query.headers.get("origin")
    if Query.method != "GET" and Origin is not None and Origin != f"http://{Query.headers.get('host')}":
        return JSONResponse({"detail": "Запрос с другого сайта отклонён."}, 403)
    Reply = await Next(Query)
    Reply.headers["Content-Security-Policy"] = Rules
    Reply.headers["X-Content-Type-Options"] = "nosniff"
    Reply.headers["Referrer-Policy"] = "no-referrer"
    Reply.headers["Cache-Control"] = "no-cache"
    return Reply


def Take(Key):
    if Key not in Scenes:
        raise HTTPException(404, "Эта запись больше не открыта. Откройте файл ещё раз.")
    return Scenes[Key]


@Site.get("/api/state")
def Status():
    return State


@Site.get("/api/scenes")
def List():
    Result = []
    for Item in Scenes.values():
        if not Item.Info.get("own"):
            Result.append(dict(id=Item.Info["id"], title=Item.Info["title"]))
    return Result


@Site.get("/api/scenes/{Key}")
def Show(Key: str):
    return Take(Key).Info


@Site.get("/media/{Key}/{Name}")
def File(Key: str, Name: str):
    Item = Take(Key)
    Voices = [f"voice{I + 1}.wav" for I in range(len(Item.Voices))]
    if Name in Media:
        Kind = Media[Name]
    elif Name in Voices:
        Kind = "audio/wav"
    else:
        raise HTTPException(404, "Такого файла нет.")
    if not (Item.Folder / Name).is_file():
        raise HTTPException(404, "Такого файла нет.")
    return FileResponse(Item.Folder / Name, media_type=Kind)


class Change(BaseModel):
    frame: int = Field(ge=0)
    levels: list[float] = Field(min_length=1, max_length=6)
    squeezed: bool = False


class Plan(BaseModel):
    page: str = Field(max_length=40)
    scene: str
    changes: list[Change] = Field(min_length=1, max_length=400)


@Site.post("/api/run")
def Run(Order: Plan):
    Item = Take(Order.scene)
    Changes = [One.model_dump() for One in Order.changes]
    Moments = [One["frame"] for One in Changes]
    if Moments[0] != 0 or Moments != sorted(set(Moments)) or Moments[-1] >= Item.Frames:
        raise HTTPException(422, "Неверный порядок изменений.")
    for One in Changes:
        if len(One["levels"]) != len(Item.Voices) or not all(-30 <= Level <= 12 for Level in One["levels"]):
            raise HTTPException(422, "Неверная громкость.")
    if State["model"] == "loading":
        raise HTTPException(503, "Модель ещё загружается.")
    if State["model"] == "failed":
        raise HTTPException(500, State["message"])
    Turn = Work.Next(Order.page)

    def Lines():
        try:
            for Reply in Work.Follow(Item, Changes, Order.page, Turn):
                yield json.dumps(Reply, ensure_ascii=False, separators=(",", ":")) + "\n"
        except RuntimeError as Problem:
            print(f"Расчёт прервался: {Problem}", flush=True)
            yield json.dumps({"error": Reason(Problem)}, ensure_ascii=False) + "\n"

    return StreamingResponse(Lines(), media_type="application/x-ndjson")


@Site.post("/api/own")
async def Open(Query: Request):
    """Файл приходит телом запроса и сразу пишется на диск."""
    for Item in Tasks.values():
        Item.Stop = True
    Item = Task(Site.state.Folder, "Своё видео")
    Total = 0
    with Item.Source.open("xb") as Output:
        async for Part in Query.stream():
            Total += len(Part)
            if Total > Largest:
                Output.close()
                Item.Clear()
                raise HTTPException(413, "Файл больше 500 МБ.")
            Output.write(Part)
    Tasks[Item.Key] = Item
    Thread(target=Finish, args=(Item,), daemon=True).start()
    return {"id": Item.Key}


def Finish(Item):
    if Item.Run():
        Scenes[Item.Key] = Scene(Item.Folder)
        Item.State = "ready"


@Site.get("/api/own/{Key}")
def Progress(Key: str):
    if Key not in Tasks:
        raise HTTPException(404, "Такой загрузки нет.")
    Item = Tasks[Key]
    return dict(state=Item.State, share=round(Item.Share, 3), message=Item.Message)


@Site.delete("/api/own/{Key}")
def Cancel(Key: str):
    if Key in Tasks:
        Tasks[Key].Stop = True
    return {"state": "stopped"}


Site.mount("/", StaticFiles(directory=Here / "web", html=True))
