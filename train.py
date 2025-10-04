# -*- coding: utf-8 -*-
"""
Модуль для подготовки данных и обучения ансамбля CatBoost моделей для прогнозирования финансовых временных рядов

Основной пайплайн:
1. Загрузка и предобработка данных свечей
2. Создание расширенных временных признаков через агрегации
3. Трансформация временных рядов в табличный формат для ML
4. Обучение ансамбля из 8 моделей CatBoost для каждого финансового показателя
5. Сохранение обученных моделей для последующего использования
"""

import pandas as pd
import numpy as np
from datetime import datetime
from catboost import CatBoostRegressor, Pool
from tqdm import tqdm
import os
from sklearn.metrics import root_mean_squared_error

import warnings

# Ignore all warnings
warnings.filterwarnings("ignore")

def date_to_int(date_str):
    """
    Конвертирует строку даты в целочисленный timestamp (количество дней с 1970-01-01)
    
    Args:
        date_str (str): Дата в формате 'YYYY-MM-DD'
        
    Returns:
        int: Количество дней с эпохи Unix
    """
    date = datetime.strptime(date_str, "%Y-%m-%d")
    epoch = datetime(1970, 1, 1)
    delta = date - epoch
    return int(delta.days)

def load_and_preprocess_data(file_path='candles.csv'):
    """
    Загружает и предобрабатывает данные финансовых свечей
    
    Args:
        file_path (str): Путь к CSV файлу с данными
        
    Returns:
        tuple: (data, tickers, ticker_data_map)
            - data: исходный DataFrame
            - tickers: список уникальных тикеров
            - ticker_data_map: словарь с данными по каждому тикеру
    """
    print("📊 Загрузка и предобработка данных...")
    
    # Загрузка данных
    data = pd.read_csv(file_path)
    
    # Конвертация дат в числовой формат для более удобной обработки
    data['timestamp'] = data['begin'].apply(date_to_int)
    
    # Получение списка уникальных тикеров
    tickers = data['ticker'].unique()
    print(f"   Найдено тикеров: {len(tickers)}")
    
    # Создание словаря с отсортированными данными по каждому тикеру
    ticker_data_map = {}
    for ticker in tickers:
        ticker_data_map[ticker] = data[data['ticker'] == ticker].sort_values('timestamp')
        print(f"   {ticker}: {len(ticker_data_map[ticker])} записей")
    
    return data, tickers, ticker_data_map

def create_aggregated_features(ticker_data_map):
    """
    Создает расширенные признаки через агрегации по скользящим окнам
    
    Args:
        ticker_data_map (dict): Словарь с данными по тикерам
        
    Returns:
        dict: Обновленный словарь с добавленными агрегированными признаками
    """
    print("\n🔧 Создание агрегированных признаков...")
    
    # Колонки для агрегации
    columns_to_aggregate = ['open', 'close', 'high', 'low', 'volume']
    
    # Временные окна для агрегации: (начало_окна, конец_окна)
    window_times = [(0, 2), (3, 6), (7, 13), (14, 29), (30, 89)]
    
    # Словарь функций агрегации
    agg_function_map = {
        "sum": np.sum,
        "mean": np.mean,
        "std": np.std,
        "var": np.var,
        "median": np.median,
        "min": np.min,
        "max": np.max,
        "quantile_25": lambda x: np.quantile(x, q=0.25),
        "quantile_75": lambda x: np.quantile(x, q=0.75),
        "iqr": lambda x: np.quantile(x, q=0.75) - np.quantile(x, q=0.25),
        "skew_lambda": lambda x: (np.mean((x - np.mean(x)) ** 3)) / (np.std(x, ddof=0) ** 3) if np.std(x) > 0 else 0,
        "kurt_lambda": lambda x: (np.mean((x - np.mean(x)) ** 4)) / (np.std(x, ddof=0) ** 4) - 3 if np.std(x) > 0 else -3,
        "range": lambda x: np.max(x) - np.min(x),
        "first": lambda x: x[0],
        "last": lambda x: x[-1],
    }
    
    # Применение агрегаций для каждого тикера
    for ticker, data_ticker in ticker_data_map.items():
        print(f"   Обработка {ticker}...")
        
        for l, r in window_times:
            window_size = r - l + 1
            
            for col in columns_to_aggregate:
                for func_name, func_object in agg_function_map.items():
                    # Создание имени нового признака: {колонка}_agg_{функция}_{начало}_{конец}
                    new_col_name = f'{col}_agg_{func_name}_{l}_{r}'
                    
                    # Применение скользящего окна с агрегацией
                    rolling_obj = data_ticker[col].shift(l).rolling(window=window_size, min_periods=1)
                    data_ticker[new_col_name] = rolling_obj.apply(func_object, raw=True)
    
    # Удаление первых 90 строк (из-за накопления окон агрегации)
    for ticker_key in ticker_data_map.keys():
        ticker_data_map[ticker_key] = ticker_data_map[ticker_key].iloc[90:]
    
    print("   ✓ Агрегированные признаки созданы")
    return ticker_data_map

def transform_timeseries_to_ml_dataset(df, window_size=7, target_shift=8):
    """
    Трансформирует временной ряд в табличный формат для машинного обучения
    
    Args:
        df (DataFrame): Исходный временной ряд
        window_size (int): Размер окна для признаков
        target_shift (int): Сдвиг для целевой переменной
        
    Returns:
        DataFrame: Табличный датасет для ML
    """
    feature_columns = ['open', 'close', 'high', 'low', 'volume']
    new_rows = []
    
    # Количество возможных окон в данных
    num_windows = len(df) // target_shift
    
    for w in range(num_windows):
        # Определение границ окна признаков и целевой переменной
        start = w * target_shift
        window_end = start + window_size
        target_index = start + target_shift - 1
        
        # Извлечение окна признаков
        window = df.iloc[start:window_end]
        
        # Создание новой строки с признаками
        new_row = {}
        
        # Признаки из окна: {индекс}_{колонка}
        for i in range(window_size):
            for col in feature_columns:
                new_row[f'{i}_{col}'] = window.iloc[i][col]
        
        # Целевые переменные
        for target in feature_columns:
            new_row[f'target_{target}'] = df.iloc[target_index][target]
        
        new_rows.append(new_row)
    
    return pd.DataFrame(new_rows)

def create_ml_datasets(ticker_data_map, tickers):
    """
    Создает ML датасеты для каждого тикера с разными сдвигами
    
    Args:
        ticker_data_map (dict): Данные по тикерам
        tickers (list): Список тикеров
        
    Returns:
        dict: Словарь с датасетами для каждого тикера и сдвига
    """
    print("\n🔄 Трансформация в ML формат...")
    
    tickers_datasets = {}
    
    for ticker in tickers:
        # Создание 8 различных датасетов с разными сдвигами (0-7)
        tickers_datasets[ticker] = [
            transform_timeseries_to_ml_dataset(ticker_data_map[ticker].shift(-i)) 
            for i in range(8)
        ]
        print(f"   {ticker}: создано {len(tickers_datasets[ticker])} датасетов")
    
    # Заполнение пропущенных значений
    cleaned_datasets = {}
    for ticker in tickers_datasets.keys():
        cleaned_datasets[ticker] = {}
        for i in range(len(tickers_datasets[ticker])):
            cleaned_datasets[ticker][i] = tickers_datasets[ticker][i].fillna(0)
    
    print("   ✓ ML датасеты подготовлены")
    return cleaned_datasets

def preprocess_merged_dataset(merged_df, n_dummy_rows=100):
    """
    Добавляет dummy данные для улучшения обучения моделей
    
    Args:
        merged_df (DataFrame): Объединенный датасет
        n_dummy_rows (int): Количество dummy строк
        
    Returns:
        DataFrame: Датасет с добавленными dummy данными
    """
    # Создание dummy данных через семплирование
    if len(merged_df) >= n_dummy_rows:
        dummy_df = merged_df.sample(n=n_dummy_rows, random_state=42).copy()
    else:
        dummy_df = merged_df.sample(n=n_dummy_rows, replace=True, random_state=42).copy()
    
    # Помечаем dummy данные
    dummy_df['ticker'] = 'dummy'
    
    # Объединение с исходными данными
    final_df = pd.concat([merged_df, dummy_df], ignore_index=True)
    return final_df

def merge_datasets_for_cb_num(tickers_datasets, cb_num):
    """
    Объединяет датасеты всех тикеров для конкретного сдвига
    
    Args:
        tickers_datasets (dict): Датасеты по тикерам и сдвигам
        cb_num (int): Номер сдвига (0-7)
        
    Returns:
        DataFrame: Объединенный датасет
    """
    merged_parts = []
    
    for ticker in tickers_datasets:
        if cb_num in tickers_datasets[ticker]:
            df = tickers_datasets[ticker][cb_num].copy()
            if not df.empty and 'target_close' in df.columns:
                df['ticker'] = ticker  # Добавляем тикер как категориальный признак
                merged_parts.append(df)
    
    if not merged_parts:
        raise ValueError(f"No valid data for cb_num={cb_num} across all tickers")
    
    merged_df = pd.concat(merged_parts, ignore_index=True)
    return merged_df

def train_catboost_model(df, model_name, cat_features=['ticker'], target='target_close'):
    """
    Обучает одну модель CatBoost
    
    Args:
        df (DataFrame): Данные для обучения
        model_name (str): Имя модели для сохранения
        cat_features (list): Список категориальных признаков
        target (str): Целевая переменная
        
    Returns:
        CatBoostRegressor: Обученная модель
    """
    # Подготовка признаков и целевой переменной
    drop_cols = [col for col in df.columns if 'target' in col]
    X = df.drop(columns=drop_cols)
    y = df[target]
    
    # Создание CatBoost Pool
    train_pool = Pool(data=X, label=y, cat_features=cat_features)
    
    # Инициализация и настройка модели
    model = CatBoostRegressor(
        iterations=1000,        # Количество итераций
        depth=8,               # Глубина деревьев
        learning_rate=0.01,    # Скорость обучения
        loss_function='RMSE',  # Функция потерь
        task_type='CPU',       # Использование CPU
        random_seed=42,        # Seed для воспроизводимости
        verbose=250            # Вывод прогресса каждые 100 итераций
    )
    
    # Обучение модели
    model.fit(train_pool)
    
    # Сохранение модели
    # model.save_model(f'{model_name}.cbm')
    
    return model

def train_all_models(tickers_datasets, target):
    """
    Обучает ансамбль из 8 моделей для конкретного таргета
    
    Args:
        tickers_datasets (dict): Датасеты для обучения
        target (str): Целевая переменная
        
    Returns:
        list: Список обученных моделей (cb_num, model)
    """
    print(f"\n🎯 Обучение моделей для target: {target}")
    models = []
    
    # Обучение 8 моделей для разных сдвигов
    for cb_num in tqdm(range(8), desc=f"Training for {target}", unit="model"):
        try:
            # Объединение данных для текущего сдвига
            merged_df = merge_datasets_for_cb_num(tickers_datasets, cb_num)
            
            # Добавление dummy данных
            processed_df = preprocess_merged_dataset(merged_df, n_dummy_rows=100)
            
            # Разделение на train/test
            drop_cols = [col for col in processed_df.columns if 'target' in col]
            train = processed_df.iloc[:-200]  # Тренировочная часть
            test = processed_df.iloc[-199:]   # Тестовая часть
            
            # Обучение модели
            model_name = f"catboost_model_{target}_{cb_num}"
            model = train_catboost_model(train, model_name, ['ticker'], f'target_{target}')
            
            # Оценка модели
            preds = model.predict(test.drop(columns=drop_cols))
            rmse = root_mean_squared_error(preds, test[f'target_{target}'])
            print(f"   Model {cb_num} RMSE: {rmse:.4f}")
            
            models.append((cb_num, model))
            
        except Exception as e:
            print(f"   ❌ Ошибка для cb_num={cb_num}: {str(e)}")
            continue
    
    print(f"   ✓ Обучено {len(models)} моделей для {target}")
    return models

def save_models(models_targets, output_dir="./catboosts/"):
    """
    Сохраняет все обученные модели в указанную директорию
    
    Args:
        models_targets (dict): Словарь с обученными моделями
        output_dir (str): Директория для сохранения
    """
    print(f"\n💾 Сохранение моделей в {output_dir}...")
    
    # Создание директории если не существует
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"   Создана директория: {output_dir}")
    
    # Сохранение моделей для каждого таргета
    for target, models_list in models_targets.items():
        print(f"   Сохранение моделей для {target}...")
        for cb_num, model in models_list:
            model_name = f"catboost_model_target_{target}_{cb_num}"
            file_path = os.path.join(output_dir, f"{model_name}.cbm")
            try:
                model.save_model(file_path)
                print(f"     ✅ {model_name}.cbm")
            except Exception as e:
                print(f"     ❌ Ошибка сохранения {model_name}: {e}")
    
    print("🎉 Все модели успешно сохранены!")

def main():
    """
    Основной пайплайн подготовки данных и обучения моделей
    """
    print("=" * 70)
    print("🚀 ПАЙПЛАЙН ПОДГОТОВКИ ДАННЫХ И ОБУЧЕНИЯ CATBOOST МОДЕЛЕЙ")
    print("=" * 70)
    
    # 1. Загрузка и предобработка данных
    data, tickers, ticker_data_map = load_and_preprocess_data('./data/raw/participants/candles.csv')
    
    # 2. Создание агрегированных признаков
    ticker_data_map = create_aggregated_features(ticker_data_map)
    
    # 3. Трансформация в ML формат
    ml_datasets = create_ml_datasets(ticker_data_map, tickers)
    
    # 4. Обучение моделей для каждого финансового показателя
    feature_columns = ['open', 'close', 'high', 'low', 'volume']
    models_targets = {}
    
    for target in feature_columns:
        models_targets[target] = train_all_models(ml_datasets, target)
    
    # 5. Сохранение моделей
    save_models(models_targets)
    
    print("\n" + "=" * 70)
    print("✅ ПАЙПЛАЙН УСПЕШНО ЗАВЕРШЕН!")
    print("=" * 70)
    
    # Статистика по обученным моделям
    total_models = sum(len(models) for models in models_targets.values())
    print(f"\n📊 Статистика:")
    print(f"   Всего обучено моделей: {total_models}")
    for target, models in models_targets.items():
        print(f"   {target}: {len(models)} моделей")

if __name__ == "__main__":
    main()