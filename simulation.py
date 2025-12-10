"""
Simulation of Payment Transaction Stream (v2)
============================================

Более продвинутая версия:
- Неоднородный по времени поток транзакций (разная интенсивность по часам).
- Дополнительные признаки: customer_id, is_new_customer, prev_tx_count.
- Вероятность мошенничества считается логистической моделью от набора факторов.
- Строятся графики: количество транзакций во времени и fraud-rate по часам.

Для работы нужны:
    numpy
    pandas
    matplotlib
"""

import math
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
from typing import List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# --------------------------- CONFIGURATION ------------------------------------

# Общая длительность моделирования (часы)
DURATION_HOURS = 24

# Базовый средний интервал между транзакциями (секунд) при факторе интенсивности = 1
BASE_MEAN_INTERARRIVAL_SECONDS = 40.0

# Сколько разных клиентов в системе
NUM_CUSTOMERS = 5000

# Модификатор интенсивности потока по часам (0–23).
# Днём поток выше, ночью ниже.
HOURLY_INTENSITY_FACTORS = [
    0.2, 0.2, 0.2, 0.2, 0.25, 0.3,   # 0–5: глубокая ночь
    0.6, 0.9, 1.0, 1.1, 1.2, 1.3,    # 6–11: утро, рост активности
    1.4, 1.5, 1.6, 1.6, 1.5, 1.4,    # 12–17: рабочий день, пик
    1.2, 1.0, 0.8, 0.6, 0.4, 0.3     # 18–23: вечер/ночь
]

# Если None — генерируем до конца горизонта.
# Если поставить, например, 5000 — ограничиваем числом транзакций.
NUM_TRANSACTIONS = None  # type: int | None

# Для воспроизводимости
RANDOM_SEED = 42


# ------------------------- DATA STRUCTURES ------------------------------------

@dataclass
class Transaction:
    timestamp: datetime
    amount: float
    country: str
    channel: str
    card_type: str
    merchant: str
    customer_id: int
    is_new_customer: int
    prev_tx_count: int
    fraud_prob: float
    is_fraud: int

    def to_dict(self) -> dict:
        d = asdict(self)
        d["timestamp"] = self.timestamp.isoformat()
        return d


class TransactionSimulator:
    COUNTRIES = ["US", "DE", "GB", "CN", "RU", "BR", "IN", "AU", "FR", "JP"]
    CHANNELS = ["web", "mobile", "POS"]
    CARD_TYPES = ["credit", "debit"]
    MERCHANTS = [
        "electronics",
        "clothing",
        "groceries",
        "travel",
        "restaurants",
        "healthcare",
        "fuel",
    ]
    HIGH_RISK_COUNTRIES = {"CN", "RU", "BR"}

    def __init__(self, seed: int | None = None):
        self.rng = np.random.default_rng(seed)
        # статистика по клиентам: сколько транзакций он уже делал
        self.customer_tx_count: dict[int, int] = {}

    # ---------- ВЕРоятность мошенничества (логистическая модель) --------------

    def fraud_probability(
        self,
        amount: float,
        country: str,
        hour: int,
        channel: str,
        is_new_customer: bool,
        prev_tx_count: int,
        merchant: str,
    ) -> float:
        """
        Простая логистическая модель:
            p = 1 / (1 + exp(-z))

        z = w0 + sum(w_i * feature_i)

        Чем больше z, тем выше вероятность мошенничества.
        """
        z = -3.5  # базовый уровень (около 3-5% fraud)

        high_amount = amount > 500
        very_high_amount = amount > 2000
        night = 0 <= hour < 6
        risky_country = country in self.HIGH_RISK_COUNTRIES
        mobile = channel == "mobile"
        travel_or_electronics = merchant in {"travel", "electronics"}

        if high_amount:
            z += 1.0
        if very_high_amount:
            z += 0.7
        if risky_country:
            z += 1.5
        if night:
            z += 0.7
        if mobile:
            z += 0.4
        if is_new_customer:
            z += 0.6
        if travel_or_electronics:
            z += 0.3

        # если клиент очень активен (много транзакций подряд) — подозрительно
        activity_factor = min(prev_tx_count, 8) * 0.15
        z += activity_factor

        # логистическая функция
        prob = 1.0 / (1.0 + math.exp(-z))
        # на всякий случай ограничим
        return max(0.0, min(prob, 1.0))

    # ------------------------ Сама симуляция ----------------------------------

    def simulate(self, num_transactions: int | None = None) -> List[Transaction]:
        horizon_seconds = DURATION_HOURS * 3600
        start_time = datetime.now()
        current_time = start_time

        events: List[Transaction] = []
        produced = 0

        while (current_time - start_time).total_seconds() < horizon_seconds:
            if num_transactions is not None and produced >= num_transactions:
                break

            hour = current_time.hour
            intensity_factor = HOURLY_INTENSITY_FACTORS[hour]
            # масштаб экспоненциального распределения:
            # чем выше intensity_factor, тем меньше ожидание и тем чаще события
            scale = BASE_MEAN_INTERARRIVAL_SECONDS / max(intensity_factor, 0.01)
            interval = float(self.rng.exponential(scale=scale))
            current_time += timedelta(seconds=interval)

            # выбираем клиента
            customer_id = int(self.rng.integers(1, NUM_CUSTOMERS + 1))
            prev_tx = self.customer_tx_count.get(customer_id, 0)
            is_new_customer = 1 if prev_tx == 0 else 0

            # генерируем признаки транзакции
            # Логнормальное распределение даёт правый "хвост" (много мелких сумм, мало крупных)
            amount = float(self.rng.lognormal(mean=4.0, sigma=0.7))  # ~ от десятков до тысяч
            country = str(self.rng.choice(self.COUNTRIES))
            channel = str(self.rng.choice(self.CHANNELS, p=[0.5, 0.3, 0.2]))
            card_type = str(self.rng.choice(self.CARD_TYPES, p=[0.7, 0.3]))
            merchant = str(self.rng.choice(self.MERCHANTS))

            hour = current_time.hour  # мог поменяться после добавления interval
            prob = self.fraud_probability(
                amount=amount,
                country=country,
                hour=hour,
                channel=channel,
                is_new_customer=bool(is_new_customer),
                prev_tx_count=prev_tx,
                merchant=merchant,
            )
            is_fraud = int(self.rng.random() < prob)

            events.append(
                Transaction(
                    timestamp=current_time,
                    amount=round(amount, 2),
                    country=country,
                    channel=channel,
                    card_type=card_type,
                    merchant=merchant,
                    customer_id=customer_id,
                    is_new_customer=is_new_customer,
                    prev_tx_count=prev_tx,
                    fraud_prob=prob,
                    is_fraud=is_fraud,
                )
            )

            self.customer_tx_count[customer_id] = prev_tx + 1
            produced += 1

        return events


# ----------------------- ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ ------------------------------

def generate_dataframe(simulator: TransactionSimulator, n: int | None = None) -> pd.DataFrame:
    transactions = simulator.simulate(num_transactions=n)
    df = pd.DataFrame([tx.to_dict() for tx in transactions])
    return df


def compute_summary(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["hour"] = df["timestamp"].dt.hour

    by_hour = (
        df.groupby("hour")["is_fraud"]
        .agg(count="count", fraud_rate="mean")
        .reset_index()
    )

    by_country = (
        df.groupby("country")["is_fraud"]
        .agg(count="count", fraud_rate="mean")
        .reset_index()
        .sort_values("fraud_rate", ascending=False)
    )

    by_channel = (
        df.groupby("channel")["is_fraud"]
        .agg(count="count", fraud_rate="mean")
        .reset_index()
        .sort_values("fraud_rate", ascending=False)
    )

    return by_hour, by_country, by_channel


# --------------------------- ПОСТРОЕНИЕ ГРАФИКОВ ------------------------------

def plot_transactions_over_day(df: pd.DataFrame, filename: str = "transactions_over_day.png"):
    """
    График количества транзакций во времени (например, с шагом 5 минут).
    """
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.set_index("timestamp").sort_index()

    # агрегация по 5 минут
    counts = df["is_fraud"].resample("5min").count()

    plt.figure(figsize=(10, 4))
    plt.plot(counts.index, counts.values)
    plt.title("Количество транзакций во времени (шаг 5 минут)")
    plt.xlabel("Время")
    plt.ylabel("Число транзакций")
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()


def plot_fraud_rate_by_hour(by_hour: pd.DataFrame, filename: str = "fraud_rate_by_hour.png"):
    """
    Столбчатый график доли мошеннических транзакций по часам.
    """
    plt.figure(figsize=(8, 4))
    plt.bar(by_hour["hour"], by_hour["fraud_rate"])
    plt.title("Доля мошеннических транзакций по часам")
    plt.xlabel("Час суток")
    plt.ylabel("Fraud rate")
    plt.xticks(range(0, 24))
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()


# ------------------------------- MAIN -----------------------------------------

def main():
    simulator = TransactionSimulator(seed=RANDOM_SEED)
    df = generate_dataframe(simulator, NUM_TRANSACTIONS)

    out_csv = "simulated_transactions_v2.csv"
    df.to_csv(out_csv, index=False)
    print(f"Generated {len(df)} transactions. Saved to {out_csv}.")

    by_hour, by_country, by_channel = compute_summary(df)

    print("\nFraud rate by hour of day:")
    print(by_hour)

    print("\nFraud rate by country:")
    print(by_country)

    print("\nFraud rate by channel:")
    print(by_channel)

    # строим графики
    plot_transactions_over_day(df)
    plot_fraud_rate_by_hour(by_hour)
    print("\nSaved plots: transactions_over_day.png, fraud_rate_by_hour.png")


if __name__ == "__main__":
    main()
