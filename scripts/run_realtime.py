"""Одновременный реалтайм ОДНОЙ командой: робот в Unity + плеер каналов вместе.

Порт прибора слушать может только один процесс, поэтому внутри:
    прибор(6321) -> udp_fanout -> копии на 6322 (робот) и 6323 (плеер)
и оба потребителя стартуют сами. Ctrl+C останавливает всё.

Запуск:
    python scripts/run_realtime.py                       # робот + плеер, порт 6321
    python scripts/run_realtime.py --accel               # + оси акселерометра в плеере
    python scripts/run_realtime.py --no-player           # только робот
    python scripts/run_realtime.py --in-port 6321 --checkpoint data/models/cnn_transformer.pt
"""
import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UNITY_PORT_IN, PLAYER_PORT_IN = 6322, 6323


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-port", type=int, default=6321, help="UDP-порт прибора")
    ap.add_argument("--checkpoint", default="data/models/cnn_transformer.pt")
    ap.add_argument("--unity-port", type=int, default=5005, help="порт, куда слать в Unity")
    ap.add_argument("--no-player", action="store_true", help="не запускать плеер")
    ap.add_argument("--no-unity", action="store_true", help="не запускать робота")
    ap.add_argument("--accel", action="store_true", help="плеер: показать акселерометр")
    a = ap.parse_args()
    py = sys.executable

    outs = ([str(UNITY_PORT_IN)] if not a.no_unity else []) + \
           ([str(PLAYER_PORT_IN)] if not a.no_player else [])
    if not outs:
        print("Нечего запускать (и --no-unity, и --no-player).")
        return

    procs = []
    def start(cmd, name):
        print(f"  запуск: {name}")
        procs.append(subprocess.Popen(cmd, cwd=ROOT))

    # 1) fan-out потока прибора на локальные порты
    start([py, "scripts/udp_fanout.py", str(a.in_port), *outs],
          f"fanout {a.in_port} -> {', '.join(outs)}")
    time.sleep(0.6)
    # 2) робот Unity берёт копию с 6322
    if not a.no_unity:
        start([py, "-m", "utils.unity_stream", "--udp", str(UNITY_PORT_IN),
               "--checkpoint", a.checkpoint, "--port", str(a.unity_port)], "робот (unity_stream)")
    # 3) плеер каналов берёт копию с 6323
    if not a.no_player:
        cmd = [py, "scripts/emg_player.py", "--udp", str(PLAYER_PORT_IN)]
        if a.accel:
            cmd.append("--accel")
        start(cmd, "плеер (emg_player)")

    print("\nВсё запущено. Ctrl+C — остановить всё.")
    try:
        while all(p.poll() is None for p in procs):
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        for p in procs:
            try:
                p.terminate()
            except Exception:
                pass
        print("\nОстановлено.")


if __name__ == "__main__":
    main()
