"""Единая конфигурация пайплайна для сырых данных с майки (8 EMG + 3 гиро)."""
from dataclasses import dataclass, field
from typing import List


@dataclass
class Config:
    # --- каналы ---
    n_emg: int = 8                 # emg1..emg8
    use_gyro: bool = True          # добавлять ли gyrox/y/z как доп. каналы
    n_gyro: int = 3

    # --- препроцессинг ---
    trim_sec: float = 7.0          # обрезать по столько секунд с каждого конца записи
    fs_target: int = 300           # = родная частота прибора: апсемплинг не нужен,
                                   # resample_to становится no-op (страховка для др. частот)
    band_low: float = 1.0          # нижняя граница полосы EMG, Гц. Одна широкая полоса 1-135
                                   # вместо 20-135 + отдельный блок 0.5-5: те же частоты, но
                                   # 11 каналов вместо 19, и покой отделяется лучше (см. статью)
    band_high: float = 140.0       # верхняя; будет ограничена ~0.9*Найквиста устройства
    filter_order: int = 4
    notch_freq: float = 50.0       # сетевая наводка
    notch_q: float = 30.0
    zscore: bool = True            # применять ли нормализацию EMG вообще
    norm: str = "zscore"           # "zscore" = по-канальная (стирает соотношение амплитуд);
                                   # "robust" = единый масштаб на все каналы (сохраняет,
                                   # какая мышца громче — важно для curl↔lateral)

    # --- нарезка на окна ---
    window_sec: float = 0.4        # длина окна, с (движение видно шире, чем 200мс)
    step_sec: float = 0.15         # шаг окна, с

    # --- детекция повторов (count_mask / estimate_rep_count) ---
    # авто по автокорреляции ненадёжно при переменном темпе, поэтому фикс. дефолты,
    # подобранные под «различимые повторы с паузами». Меняй под свой темп.
    rep_smooth_ms: float = 300.0   # сглаживание огибающей (сворачивает рябь внутри повтора)
    rep_min_gap_ms: float = 1800.0 # фикс. зазор между повторами (если авто выключено)
    rep_prominence: float = 0.15   # порог выраженности пика (доля динамич. диапазона)
    # ожидаемый диапазон повторов на файл: зазор подбирается ПОД файл, чтобы попасть в него
    # (устойчиво к разному темпу). rep_target_hi<=0 -> авто выкл, берётся rep_min_gap_ms.
    rep_target_lo: int = 40
    rep_target_hi: int = 50

    # каналы EMG (0-индекс), которые ЗАГЛУШИТЬ: не участвуют в масштабе нормировки и
    # обнуляются на входе модели. Для wide-конфига грудные emg1,2 (индексы 0,1) —
    # шумные, «всегда громкие», корёжат нормировку и не отвечают за движения.
    mute_emg: tuple = ()

    # низкочастотные каналы: движение видно не только всплеском в EMG-полосе, но и
    # медленным сдвигом уровня канала (0.5-5 Гц). Сами эти частоты нужны, но отдельный блок
    # каналов под них — нет: полоса band_low..band_high их уже содержит. Проверено прогоном:
    # по движениям одинаково, по покою лучше без разделения. True — старая схема, 19 каналов.
    use_low: bool = False
    low_band_low: float = 0.5
    low_band_high: float = 5.0

    # инженерные признаки окна (Hudgins: MAV/WL/ZC/SSC по EMG + направление акс) —
    # отдельной веткой в модель; устойчивы к грязному сигналу сухих электродов
    use_feat: bool = False   # Hudgins не дали прироста (CNN извлекает сам); код оставлен

    # instance-нормировка окна внутри модели (по группам каналов) — против domain shift
    # между сеансами: каждое окно само-нормируется, разрыв train/test распределений меньше
    in_norm: bool = False  # проверено: хуже (выкидывает уровень активности)

    # --- задача ---
    # 'side'  -> левая/правая (бинарная)
    # 'movement' -> тип движения (multi-class)
    # 'movement_side' -> движение x сторона (комбинированная)
    task: str = "side"

    # --- обучение ---
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    max_epochs: int = 200
    patience: int = 25             # ранняя остановка по val-F1
    seed: int = 42
    device: str = "mps"            # 'mps' (Mac/Metal) | 'cuda' | 'cpu' (train.py сам подстроит)

    # --- модель CNN-Transformer ---
    cnn_hidden: int = 32           # каналов на каждую свёртку в multi-scale блоке
    cnn_kernels: List[int] = field(default_factory=lambda: [3, 7, 15])
    d_model: int = 96              # размерность после свёртки по каналам
    downsample: int = 4            # уменьшение временного разрешения (stride)
    n_heads: int = 4
    n_layers: int = 3
    ff_dim: int = 192
    dropout: float = 0.2

    @property
    def n_channels(self) -> int:
        emg = self.n_emg * (2 if self.use_low else 1)   # EMG-полоса (+ низкочастотные)
        return emg + (self.n_gyro if self.use_gyro else 0)

    @property
    def n_feat(self) -> int:
        return (self.n_emg * 4 + 3) if self.use_feat else 0   # MAV/WL/ZC/SSC + 3 оси акс

    @property
    def window_len(self) -> int:
        return int(round(self.window_sec * self.fs_target))

    @property
    def step_len(self) -> int:
        return int(round(self.step_sec * self.fs_target))
