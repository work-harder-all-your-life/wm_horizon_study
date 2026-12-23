# World Model horizon study

Влияние длины горизонта планирования world model на безопасность, комфорт и эффективность управления автомобилем в симуляторе Highway-env.

## Структура репозитория
- `checkpoints/` — веса world model (в .gitignore)
- `configs/` — конфиги
- `data/` — датасеты переходов (в .gitignore)
- `results/` — таблицы и графики
- `src/` — программный код (env wrapper, world model, planner, metrics, predict, train, eval, stats)

## Воспроизведение
1. Сбор датасетов переходов:
```bash
for s in 0 1 2; do
  python -m src.collect --env highway-v0 --cars 10 --seed $s --episodes 300 \
      --out data/highway_low_seed_${s}.npz
  python -m src.collect --env highway-v0 --cars 20 --seed $s --episodes 300 \
      --out data/highway_high_seed_${s}.npz
done
```

2. Обучение World Model на собранных данных:
```bash
for sc in low high; do
  for s in 0 1 2; do
    python -m src.train_wm \
      --data data/highway_${sc}_seed_${s}.npz \
      --out checkpoints/wm_highway_${sc}_seed_${s}.pt \
      --steps 200000 --patience 5000 --seed $s
  done
done
```

3. Предсказание MSE на конкретном горизонте планирования H:
```bash
python -m src.predict
```

4. Оценка в рамках закрытого контура:
```bash
python -m src.eval
```

5. Результаты (таблицы и графики):
```bash
python -m src.stats
```

## Требования
- Python 3.11
- Зависимости: `pip install -r requirements.txt`
  (gymnasium 0.29.1, highway-env 1.9.1, torch 2.4, stable-baselines3 2.3.2,
   numpy, scipy, pandas, matplotlib, seaborn, tqdm, pyyaml)
- CPU достаточно; GPU не обязателен

## Ожидаемые результаты
После выполнения всех 5 шагов:
- `results/closed_loop_metrics.csv` — 440 строк (420 CEM + 20 random)
- `results/prediction_mse_summary.csv` — 42 строки
- `results/tables/*.csv` — 7 таблиц (Friedman, Wilcoxon, Spearman, Spearman Pooled, CI, baseline, per-seed)
- `results/figures/*.png` — 6 графиков

## Ориентировочное время
1. Сбор 6 датасетов: ~40 мин
2. Обучение 6 world models: ~1.5 ч
3. Prediction MSE: ~2 мин
4. Closed-loop evaluation: ~4 ч
5. Stats + figures: ~2 мин
