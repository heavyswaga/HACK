import pandas as pd
import numpy as np
from catboost import CatBoostRegressor
import warnings
warnings.filterwarnings('ignore')

class AutoregressiveInferenceWithProfit:
    """
    Авторегрессионный инференс с таргетом арифметической доходности
    """
    
    def __init__(self, model_dir="catboosts"):
        self.model_dir = model_dir
        self.models = {}
        self.targets = ['close', 'open', 'high', 'low', 'volume']
        
        # Параметры агрегаций как в обучении
        self.columns_to_aggregate = ['open', 'close', 'high', 'low', 'volume']
        self.window_times = [(0, 2), (3, 6), (7, 13), (14, 29), (30, 89)]
        self.agg_function_map = {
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
        
    def load_models(self):
        """Загрузка всех обученных моделей из папки catboosts"""
        print("📥 Загрузка моделей...")
        
        for target in self.targets:
            self.models[target] = {}
            for cb_num in range(8):
                try:
                    model_path = f"{self.model_dir}/catboost_model_{target}_{cb_num}.cbm"
                    self.models[target][cb_num] = CatBoostRegressor().load_model(model_path)
                    print(f"   ✓ Загружена модель для {target}, cb_num={cb_num}")
                except Exception as e:
                    print(f"   ✗ Ошибка загрузки модели {target}_{cb_num}: {e}")
        
        total_loaded = sum(len(models) for models in self.models.values())
        print(f"   Всего загружено моделей: {total_loaded}")
    
    def load_additional_history(self, base_path):
        """
        Загрузка дополнительной истории из candles.csv и candles2.csv
        """
        print("📊 Загрузка дополнительной истории...")
        
        additional_data = []
        
        # Пробуем загрузить candles.csv
        try:
            candles_path = f"{base_path}/candles.csv"
            candles_data = pd.read_csv(candles_path)
            candles_data['begin'] = pd.to_datetime(candles_data['begin'])
            additional_data.append(candles_data)
            print(f"   ✓ Загружен candles.csv: {len(candles_data)} строк")
        except Exception as e:
            print(f"   ✗ Ошибка загрузки candles.csv: {e}")
        
        # Пробуем загрузить candles2.csv
        try:
            candles2_path = f"{base_path}/candles2.csv"
            candles2_data = pd.read_csv(candles2_path)
            candles2_data['begin'] = pd.to_datetime(candles2_data['begin'])
            additional_data.append(candles2_data)
            print(f"   ✓ Загружен candles2.csv: {len(candles2_data)} строк")
        except Exception as e:
            print(f"   ✗ Ошибка загрузки candles2.csv: {e}")
        
        if additional_data:
            combined_additional = pd.concat(additional_data, ignore_index=True)
            combined_additional = combined_additional.sort_values(['ticker', 'begin'])
            print(f"   Всего дополнительной истории: {len(combined_additional)} строк")
            return combined_additional
        else:
            print("   ⚠️  Не удалось загрузить дополнительную историю")
            return pd.DataFrame()
    
    def compute_aggregations(self, data_ticker):
        """
        Вычисление агрегаций как в обучении
        """
        data = data_ticker.copy()
        
        for l, r in self.window_times:
            window_size = r - l + 1
            for col in self.columns_to_aggregate:
                for func_name, func_object in self.agg_function_map.items():
                    new_col_name = f'{col}_agg_{func_name}_{l}_{r}'
                    
                    if len(data) >= window_size:
                        shifted_data = data[col].shift(l)
                        rolling_obj = shifted_data.rolling(window=window_size, min_periods=1)
                        data[new_col_name] = rolling_obj.apply(func_object, raw=True)
                    else:
                        data[new_col_name] = np.nan
        
        return data
    
    def prepare_features_for_day(self, window_data, day_offset):
        """
        Подготовка фичей для конкретного дня предсказания с агрегациями
        """
        features = {}
        
        # Базовые фичи из окна (формат i_col)
        for i in range(7):
            for col in ['open', 'close', 'high', 'low', 'volume']:
                features[f'{i}_{col}'] = window_data[col].iloc[i]
        
        # Вычисляем агрегации для всего окна
        aggregated_data = self.compute_aggregations(window_data)
        
        # Берем последнюю строку с агрегациями
        last_row = aggregated_data.iloc[-1]
        
        # Добавляем агрегированные фичи
        for col in last_row.index:
            if 'agg_' in col and not pd.isna(last_row[col]):
                features[col] = last_row[col]
        
        # Временные фичи
        features['day_offset'] = day_offset
        features['cb_num'] = day_offset % 8
        
        return features
    
    def predict_single_day(self, current_window, day_offset):
        """
        Предсказание всех показателей для одного дня
        """
        # Подготовка фичей с агрегациями
        features = self.prepare_features_for_day(current_window, day_offset)
        features_df = pd.DataFrame([features])
        
        # Добавляем тикер
        if 'ticker' in current_window.columns:
            features_df['ticker'] = current_window['ticker'].iloc[0]
        else:
            features_df['ticker'] = 'dummy'
        
        predictions = {}
        
        # Предсказание для каждого target
        for target in self.targets:
            cb_num = day_offset % 8
            if target in self.models and cb_num in self.models[target]:
                model = self.models[target][cb_num]
                try:
                    pred = model.predict(features_df)[0]
                    
                    # Ограничения для цен и объема
                    if target == 'volume':
                        pred = max(0, pred)
                    elif target in ['open', 'close', 'high', 'low']:
                        pred = max(0.01, pred)
                    
                    predictions[target] = pred
                except Exception as e:
                    print(f"   Ошибка предсказания {target}_{cb_num}: {e}")
                    predictions[target] = current_window[target].iloc[-1]
            else:
                predictions[target] = current_window[target].iloc[-1]
        
        return predictions
    
    def create_initial_window(self, historical_data, ticker, window_size=90):
        """
        Создание начального окна из исторических данных
        Используем 90 дней для корректного вычисления агрегаций
        """
        # Берем больше данных для агрегаций
        ticker_data = historical_data[historical_data['ticker'] == ticker].tail(window_size)
        
        if len(ticker_data) < window_size:
            # Дублируем данные, если недостаточно
            last_row = ticker_data.iloc[-1:].copy()
            while len(ticker_data) < window_size:
                ticker_data = pd.concat([ticker_data, last_row], ignore_index=True)
        
        # Вычисляем агрегации для начального окна
        ticker_data_with_agg = self.compute_aggregations(ticker_data)
        
        # Берем последние 7 дней для предсказания (как в обучении)
        final_window = ticker_data_with_agg.iloc[-7:].reset_index(drop=True)
        
        return final_window[['open', 'close', 'high', 'low', 'volume', 'ticker'] + 
                           [col for col in ticker_data_with_agg.columns if 'agg_' in col]]
    
    def update_window_with_predictions(self, current_window, new_predictions):
        """
        Обновление окна с новыми предсказаниями
        """
        # Создаем новую строку с предсказаниями
        new_row = pd.DataFrame([new_predictions])
        
        # Обновляем окно: удаляем самую старую строку, добавляем новую
        updated_window = pd.concat([current_window.iloc[1:], new_row], ignore_index=True)
        
        # Пересчитываем агрегации для обновленного окна
        updated_window_with_agg = self.compute_aggregations(updated_window)
        
        return updated_window_with_agg
    
    def calculate_profit_returns(self, predictions, initial_close):
        """
        Вычисление арифметической доходности по формуле: R_{t+N} = close_{t+N} / close_{t} - 1
        
        Args:
            predictions: DataFrame с предсказаниями
            initial_close: начальная цена (close_t)
        """
        results = []
        
        pred_closes = predictions['close'].values
        
        for i, (_, row) in enumerate(predictions.iterrows()):
            current_close = pred_closes[i]
            
            # Арифметическая доходность за N дней
            # R_{t+N} = close_{t+N} / close_{t} - 1
            profit_return_Nd = (current_close / initial_close) - 1
            
            # Доходность за 1 день (от предыдущего дня)
            if i == 0:
                profit_return_1d = (current_close / initial_close) - 1
            else:
                profit_return_1d = (current_close / pred_closes[i-1]) - 1
            
            # Вычисление probabilities на основе доходности
            def sigmoid(x, sensitivity=10):
                return 1 / (1 + np.exp(-sensitivity * x))
            
            pred_prob_up_1d = sigmoid(profit_return_1d)
            pred_prob_up_Nd = sigmoid(profit_return_Nd)
            
            # Clipping
            pred_prob_up_1d = np.clip(pred_prob_up_1d, 0.1, 0.9)
            pred_prob_up_Nd = np.clip(pred_prob_up_Nd, 0.1, 0.9)
            profit_return_1d = np.clip(profit_return_1d, -0.5, 0.5)
            profit_return_Nd = np.clip(profit_return_Nd, -0.5, 0.5)
            
            results.append({
                'ticker': row['ticker'],
                'day_ahead': row['day_ahead'],
                'pred_return_1d': profit_return_1d,
                'pred_return_20d': profit_return_Nd,  # для 20 дней используем накопленную доходность
                'pred_prob_up_1d': pred_prob_up_1d,
                'pred_prob_up_20d': pred_prob_up_Nd,
                'pred_close': current_close,
                'initial_close': initial_close
            })
        
        return pd.DataFrame(results)
    
    def autoregressive_predict(self, historical_data, ticker, days_ahead=20):
        """
        Авторегрессионное предсказание на days_ahead дней вперед с агрегациями
        """
        print(f"   🎯 Предсказание для {ticker} на {days_ahead} дней...")
        
        # Получаем начальную цену для расчета доходности
        initial_close = historical_data[historical_data['ticker'] == ticker]['close'].iloc[-1]
        
        # Создаем начальное окно с агрегациями
        current_window = self.create_initial_window(historical_data, ticker)
        
        predictions = []
        
        for day in range(days_ahead):
            # Предсказываем следующий день
            next_day_pred = self.predict_single_day(current_window, day)
            
            # Создаем DataFrame для предсказанного дня
            pred_df = pd.DataFrame([next_day_pred])
            pred_df['ticker'] = ticker
            pred_df['day_ahead'] = day + 1
            
            predictions.append(pred_df)
            
            # Обновляем окно с новыми предсказаниями
            current_window = self.update_window_with_predictions(current_window, next_day_pred)
            
            if (day + 1) % 5 == 0:
                print(f"      Предсказан день {day + 1}/{days_ahead}")
        
        result_df = pd.concat(predictions, ignore_index=True)
        
        # Вычисляем доходности
        result_with_profit = self.calculate_profit_returns(result_df, initial_close)
        
        print(f"   ✅ {ticker}: завершено (начальная цена: {initial_close:.2f})")
        return result_with_profit

    def run_inference(self, historical_data, days_ahead=20):
        """
        Запуск инференса для всех тикеров с расчетом арифметической доходности
        """
        print("🎯 Запуск авторегрессионного инференса с расчетом доходности...")
        
        all_predictions = []
        tickers = historical_data['ticker'].unique()
        
        print(f"   Обработка {len(tickers)} тикеров:")
        
        for ticker in tickers:
            try:
                # Авторегрессионное предсказание с расчетом доходности
                ticker_predictions = self.autoregressive_predict(historical_data, ticker, days_ahead)
                all_predictions.append(ticker_predictions)
                
            except Exception as e:
                print(f"   ✗ Ошибка для {ticker}: {e}")
                continue
        
        if all_predictions:
            final_predictions = pd.concat(all_predictions, ignore_index=True)
            print(f"\n✅ Инференс завершен. Предсказания для {len(all_predictions)} тикеров")
            return final_predictions
        else:
            raise Exception("Не удалось сделать предсказания ни для одного тикера")

    def prepare_submission_format(self, predictions, test_dates):
        """
        Подготовка данных в формате submission
        """
        submission_data = []
        
        # Создаем mapping дня предсказания на дату
        date_mapping = {}
        for i, date in enumerate(sorted(test_dates)):
            date_mapping[i + 1] = date
        
        for ticker in predictions['ticker'].unique():
            ticker_predictions = predictions[predictions['ticker'] == ticker]
            
            for _, row in ticker_predictions.iterrows():
                day_ahead = row['day_ahead']
                if day_ahead in date_mapping:
                    submission_data.append({
                        'ticker': ticker,
                        'begin': date_mapping[day_ahead],
                        'pred_return_1d': row['pred_return_1d'],
                        'pred_return_20d': row['pred_return_20d'],
                        'pred_prob_up_1d': row['pred_prob_up_1d'],
                        'pred_prob_up_20d': row['pred_prob_up_20d']
                    })
        
        return pd.DataFrame(submission_data)

def main_autoregressive_inference_with_profit():
    """Основная функция для авторегрессионного инференса с расчетом доходности"""
    
    # Инициализация
    inference = AutoregressiveInferenceWithProfit(model_dir="catboosts")
    
    # Загрузка моделей
    inference.load_models()
    
    # Загрузка тестовых данных
    print("\n📊 Загрузка тестовых данных...")
    
    test_data = pd.read_csv("data/raw/participants/public_test_candles.csv")
    test_data['begin'] = pd.to_datetime(test_data['begin'])
    
    print(f"   Загружено тестовых данных: {len(test_data)} строк")
    print(f"   Тикеры в тесте: {test_data['ticker'].unique()}")
    
    # Загрузка дополнительной истории
    base_path = "data/raw/participants"  # путь к папке с данными
    additional_data = inference.load_additional_history(base_path)
    
    # Объединяем все данные
    if not additional_data.empty:
        # Проверяем, какие тикеры есть в дополнительных данных
        additional_tickers = additional_data['ticker'].unique()
        print(f"   Тикеры в дополнительных данных: {additional_tickers}")
        
        # Объединяем данные
        all_data = pd.concat([test_data, additional_data], ignore_index=True)
        all_data = all_data.sort_values(['ticker', 'begin'])
        
        print(f"   Всего данных после объединения: {len(all_data)} строк")
        print(f"   Уникальные тикеры: {all_data['ticker'].unique()}")
    else:
        all_data = test_data
        print("   Используем только тестовые данные (дополнительная история не загружена)")
    
    # Проверяем, что данных достаточно для агрегаций
    min_data_points = 90
    for ticker in all_data['ticker'].unique():
        ticker_data = all_data[all_data['ticker'] == ticker]
        if len(ticker_data) < min_data_points:
            print(f"   ⚠️  Внимание: для тикера {ticker} только {len(ticker_data)} записей, нужно минимум {min_data_points}")
    
    # Запуск инференса
    predictions = inference.run_inference(all_data, days_ahead=20)
    
    # Подготовка submission
    test_dates = pd.date_range(
        start=all_data['begin'].max() + pd.Timedelta(days=1),
        periods=20,
        freq='D'
    )
    
    submission_df = inference.prepare_submission_format(predictions, test_dates)
    
    # Сохранение результатов
    submission_df.to_csv('catboost_profit_submission.csv', index=False)
    
    print(f"\n💾 Результаты сохранены в 'catboost_profit_submission.csv'")
    print(f"   Строк: {len(submission_df)}")
    print(f"   Тикеров: {submission_df['ticker'].nunique()}")
    
    # Статистика предсказаний
    print(f"\n📊 Статистика предсказаний:")
    print(f"   Средний pred_return_1d:  {submission_df['pred_return_1d'].mean():.6f}")
    print(f"   Средний pred_return_20d: {submission_df['pred_return_20d'].mean():.6f}")
    print(f"   Средний pred_prob_up_1d:  {submission_df['pred_prob_up_1d'].mean():.4f}")
    print(f"   Средний pred_prob_up_20d: {submission_df['pred_prob_up_20d'].mean():.4f}")
    
    # Дополнительная статистика по доходностям
    print(f"\n💰 Статистика доходностей:")
    positive_returns_1d = (submission_df['pred_return_1d'] > 0).mean()
    positive_returns_20d = (submission_df['pred_return_20d'] > 0).mean()
    print(f"   Дней с положительной доходностью 1d:  {positive_returns_1d:.1%}")
    print(f"   Дней с положительной доходностью 20d: {positive_returns_20d:.1%}")
    
    return submission_df, predictions

# Функция для анализа результатов
def analyze_predictions(predictions):
    """Анализ предсказаний"""
    print("\n🔍 Анализ предсказаний:")
    
    for ticker in predictions['ticker'].unique():
        ticker_data = predictions[predictions['ticker'] == ticker]
        final_return = ticker_data['pred_return_20d'].iloc[-1]
        initial_price = ticker_data['initial_close'].iloc[0]
        final_price = ticker_data['pred_close'].iloc[-1]
        
        print(f"   {ticker}:")
        print(f"     Начальная цена: {initial_price:.2f}")
        print(f"     Конечная цена:  {final_price:.2f}")
        print(f"     Итоговая доходность: {final_return:.2%}")
        print(f"     Средняя вероятность роста: {ticker_data['pred_prob_up_20d'].mean():.1%}")

if __name__ == "__main__":
    # Полный инференс с расчетом доходности и дополнительной историей
    submission, detailed_predictions = main_autoregressive_inference_with_profit()
    
    # Анализ результатов
    analyze_predictions(detailed_predictions)
    
    # Показать первые строки submission
    print("\n📋 Первые 10 строк submission:")
    print(submission.head(10).to_string(index=False))
    
    # Показать детальные предсказания для первого тикера
    first_ticker = detailed_predictions['ticker'].iloc[0]
    print(f"\n📈 Детальные предсказания для {first_ticker}:")
    ticker_details = detailed_predictions[detailed_predictions['ticker'] == first_ticker]
    print(ticker_details[['day_ahead', 'pred_close', 'pred_return_1d', 'pred_return_20d', 
                         'pred_prob_up_1d', 'pred_prob_up_20d']].head(10).to_string(index=False))