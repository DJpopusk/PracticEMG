# PracticEMG — команды и флаги

Распознавание движений руки по 8-канальной поверхностной ЭМГ с носимого костюма
(CNN-Transformer). Полное описание методов, экспериментов и результатов — в
[`СТАТЬЯ_проекта.md`](СТАТЬЯ_проекта.md).

Ниже — все команды и флаги проекта.

## Обучение — `scripts/train.py`

```bash
python scripts/train.py --raw-dir ~/Downloads/sessions --norm robust --clean --rep-target 40-50
```

| Флаг | По умолч. | Смысл |
|---|---|---|
| `--raw-dir` | `~/Downloads` | папка с txt-файлами |
| `--out` | `data/models/cnn_transformer.pt` | куда сохранить чекпойнт |
| `--sessions` | все | фильтр сессий: `14-18` (диапазон) или `14,15,18` (список) |
| `--norm` | `zscore` | нормировка: `zscore` (поканальная) \| `robust` (сохраняет соотношение амплитуд) |
| `--band-low` | из config | нижняя граница полосы EMG, Гц |
| `--band-high` | из config | верхняя граница; `0` = не резать сверху (highpass до Найквиста) |
| `--no-low` | — | не добавлять отдельный низкочастотный блок 0.5–5 Гц |
| `--clean` | выкл | чистка окон по распайке (выкид, где горит не та мышца) |
| `--epochs` | `100` | эпох финальной модели |
| `--eval-epochs` | `35` | эпох на фолд в LOSO/кривой обучения |
| `--no-loso` | — | пропустить честную оценку (быстрее) |
| `--rest-weight` | `1.6` | множитель веса класса rest (>1 = сильнее ловим покой) |
| `--no-augment` | — | выключить аугментацию (шум/усиление/сдвиг) |
| `--no-ask` | — | не спрашивать число повторов (взять кеш/маркеры/порог) |
| `--rep-target` | `40-50` | ожидаемый диапазон повторов/файл — зазор детектора подбирается под него; `0` = выкл |
| `--rep-smooth-ms` | `300` | сглаживание огибающей детектора |
| `--rep-min-gap-ms` | `1800` | фикс. зазор между повторами (если авто выкл) |
| `--rep-prominence` | `0.15` | порог выраженности пика |
| `--mute-emg` | — | заглушить каналы (1-индекс): `1,2,7,8` (wide) или `1,2` (triceps) |
| `--device` | авто | `mps` \| `cuda` \| `cpu` |

Ввод разметки при запуске: по каждому файлу без маркера/кеша показывает авто-оценку —
**Enter** = размечать порогом, число = задать точно. Ответы кешируются в `data/rep_counts.json`.

Быстро (только финальная модель, без LOSO):
```bash
python scripts/train.py --raw-dir ~/Downloads/sessions --norm robust --clean --no-loso --epochs 40
```

## Проверка на другом человеке — `scripts/eval_subject.py`

```bash
python scripts/eval_subject.py --model data/models/cnn_transformer.pt \
    --subject-dir ~/Downloads/person2 --adapt-session L1 --finetune-epochs 15 --clean
```

| Флаг | По умолч. | Смысл |
|---|---|---|
| `--model` | `data/models/cnn_transformer.pt` | обученный чекпойнт |
| `--subject-dir` | (обяз.) | папка с сессиями нового человека |
| `--sessions` | все | фильтр сессий |
| `--adapt-session` | первая | какую сессию взять на дообучение (few-shot) |
| `--finetune-epochs` | `15` | эпох дообучения |
| `--finetune-lr` | `3e-4` | LR дообучения (меньше, чем с нуля) |
| `--clean` | выкл | чистка по распайке (как при обучении) |
| `--device` | из чекпойнта | устройство |

Печатает **ZERO-SHOT** (без дообучения) и **FEW-SHOT** (калибровка 1 сессией) + прирост и матрицу.

## Просмотр сигнала — `scripts/emg_player.py`

```bash
python scripts/emg_player.py ~/Downloads/sessions/curl14_l.txt   # файл
python scripts/emg_player.py --udp 6321 --accel                  # живой поток прибора
python scripts/emg_player.py ~/Downloads/live.txt --replay       # проиграть запись
```
| Флаг | Смысл |
|---|---|
| `path` | txt-файл (не нужен при `--udp`) |
| `--udp [порт]` | живой поток (по умолч. 6321) |
| `--replay` | проиграть запись в реальном времени |
| `--window` | секунд в кадре (6.0) |
| `--gain` | усиление по вертикали |
| `--accel` | показать 3 оси акселерометра |

## Реалтайм в Unity — `utils/unity_stream.py`

```bash
python -m utils.unity_stream --udp 6321 --checkpoint data/models/cnn_transformer.pt --port 5005
python -m utils.unity_stream ~/Downloads/live.txt          # растущий файл
python -m utils.unity_stream ~/Downloads/meshall.txt --replay   # проиграть запись
```
| Флаг | По умолч. | Смысл |
|---|---|---|
| `source` | — | путь к txt (или с `--replay`) |
| `--udp [порт]` | 6321 | слушать прибор вместо файла |
| `--replay` | — | проиграть запись |
| `--checkpoint` | `data/models/cnn_transformer.pt` | модель |
| `--port` | 5005 | порт Unity |

## Робот + плеер ОДНОВРЕМЕННО (одна команда)

```bash
python scripts/run_realtime.py            # прибор(6321) -> робот Unity + плеер каналов вместе
python scripts/run_realtime.py --accel    # + оси акселерометра в плеере
python scripts/run_realtime.py --no-player # только робот
```
Внутри сам поднимает fan-out (6321→6322,6323) и оба потребителя. Ctrl+C — остановить всё.

| Флаг | По умолч. | Смысл |
|---|---|---|
| `--in-port` | 6321 | порт прибора |
| `--checkpoint` | `data/models/cnn_transformer.pt` | модель для робота |
| `--unity-port` | 5005 | порт Unity |
| `--no-player` / `--no-unity` | — | не запускать плеер / робота |
| `--accel` | — | плеер с акселерометром |

## UDP-диагностика (вручную)

```bash
python scripts/udp_check.py [порт]              # слушать порт и печатать, что приходит (6321)
python scripts/udp_fanout.py [in] [out...]      # 6321 -> 6322,6323 (если нужно вручную)
```

## Робот в Unity (Scene без Play)

Компонент `unity/RobotBodyReceiver.cs` помечен `[ExecuteAlways]` — робот собирается и виден
**в сцене без Play**. Если не появился: правый клик по компоненту в Inspector →
**«Собрать робота в сцене»** (есть и «Удалить робота из сцены»). Сеть/анимация включаются
только в Play; в редакторе робот статичен и его можно править.
