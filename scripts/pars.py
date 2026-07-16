import socket
import time
import os
import glob

# ===== НАСТРОЙКИ =====
WATCH_DIR = r"D:\Умный костюм\ech_monitor_v1_13\ech_monitor_v1_13\data"
UDP_IP = "10.250.41.38"               # IP вашего Mac
UDP_PORT = 6321
POLL_INTERVAL = 1.0                   # проверять раз в секунду
CHUNK_SIZE = 1400                     # размер UDP-пакета (безопасно < MTU)
# =====================

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)


def get_latest_file(directory):
    """Возвращает путь к последнему изменённому .txt файлу и его mtime.
       Если файлов нет, возвращает (None, 0)."""
    pattern = os.path.join(directory, "*.txt")
    files = glob.glob(pattern)
    if not files:
        return None, 0
    latest = max(files, key=os.path.getmtime)
    return latest, os.path.getmtime(latest)


def send_data(data):
    """Отправляет данные, разбивая их на пакеты по CHUNK_SIZE байт."""
    for i in range(0, len(data), CHUNK_SIZE):
        chunk = data[i:i + CHUNK_SIZE]
        sock.sendto(chunk, (UDP_IP, UDP_PORT))


print(f"Мониторинг папки: {WATCH_DIR}")
print(f"Отправка на {UDP_IP}:{UDP_PORT}")

current_file = None
fh = None

while True:
    latest_file, latest_mtime = get_latest_file(WATCH_DIR)

    if latest_file is None:
        print("Нет .txt файлов, ожидаю...")
        time.sleep(POLL_INTERVAL)
        continue

    # Если файл сменился (появился новый или переключились на более свежий)
    if latest_file != current_file:
        if fh:
            fh.close()
        fh = open(latest_file, "rb")   # бинарный режим
        print(f"\nНовый файл: {os.path.basename(latest_file)}")
        content = fh.read()
        if content:
            send_data(content)
            print(f"Отправлено {len(content)} байт (начальные данные)")
        current_file = latest_file
    else:
        # Файл тот же, читаем только новые данные
        data = fh.read()
        if data:
            send_data(data)
            # print(f"-> {len(data)} байт")
        else:
            time.sleep(POLL_INTERVAL)