"""Запуск демонстратора: python -m live"""
import argparse

import uvicorn

from live.Server import Site

if __name__ == "__main__":
    Options = argparse.ArgumentParser(description="Демонстратор VoxLens")
    Options.add_argument("--port", type=int, default=8910)
    Port = Options.parse_args().port
    print(f"Откройте http://127.0.0.1:{Port}", flush=True)
    uvicorn.run(Site, host="127.0.0.1", port=Port, access_log=False, log_level="warning", timeout_graceful_shutdown=2)
