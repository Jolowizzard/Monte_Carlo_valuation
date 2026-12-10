import subprocess
import csv
import math

# ==========================================
# KONFIGURACJA (zmień tylko tę liczbę po dodaniu nowego kernela)
# ==========================================
NUM_KERNELS = 5

# Opcjonalne nazwy do nagłówków CSV (jeśli jest ich mniej niż NUM_KERNELS,
# skrypt sam nada nazwy Kernel_3, Kernel_4 itd.)
KERNEL_NAMES = ["Baseline", "Shared", "Philox", "Philox4", "Grid-Stride"]

EXE_PATH = "gpu_benchmarks.exe"
OUTPUT_CSV = "wyniki_gpu.csv"

# Parametry symulacji (przekazywane do C++ oraz używane we wzorze Blacka-Scholesa)
TEST_PATHS = [10_000, 100_000, 500_000, 1_000_000, 5_000_000, 10_000_000, 50_000_000]
PATH_LENGTH = 10
WARMUP_RUNS = 2
MEASURE_RUNS = 5

S0 = 0.8
SIGMA = 0.2
DT = 1.0
STRIKE = 1.5
R = 0.0
# ==========================================


def normal_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def calculate_black_scholes_price(S0: float, K: float, sigma: float, T: float, r: float = 0.0) -> float:
    d1 = (math.log(S0 / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return S0 * normal_cdf(d1) - K * normal_cdf(d2)


def get_kernel_label(index: int) -> str:
    if index < len(KERNEL_NAMES):
        return KERNEL_NAMES[index]
    return f"Kernel_{index + 1}"


def main():
    # Jednorazowe wyliczenie ceny analitycznej Blacka-Scholesa
    T = PATH_LENGTH * DT
    bs_price = calculate_black_scholes_price(S0, STRIKE, SIGMA, T, R)
    print(f"Cena analityczna Blacka-Scholesa: {bs_price:.6f}")
    print(f"Liczba oczekiwanych kerneli: {NUM_KERNELS}\n")

    # Dynamiczne budowanie nagłówków CSV dla zadanej liczby kerneli
    headers = ["numberOfPaths", "BS_analytical_price"]
    for i in range(NUM_KERNELS):
        name = get_kernel_label(i)
        headers.extend([
            f"{name}_ms",
            f"{name}_price",
            f"{name}_BS_diff",
            f"{name}_speedup_vs_first"
        ])

    rows = []

    for paths in TEST_PATHS:
        cmd = [
            EXE_PATH,
            str("--"),
            str(paths),
            str(PATH_LENGTH),
            str(WARMUP_RUNS),
            str(MEASURE_RUNS),
            str(S0),
            str(SIGMA),
            str(DT),
            str(STRIKE),
            str(R),
        ]

        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)

        # Twój kod C++ zaczyna wypisywanie od średnika (";czas;cena;czas;cena"),
        # więc usuwamy wiodący średnik przed podziałem tekstu
        raw_tokens = proc.stdout.strip().lstrip(";").split(";")
        values = [float(val) for val in raw_tokens if val != ""]

        expected_values = NUM_KERNELS * 2
        if len(values) != expected_values:
            raise ValueError(
                f"Niezgodna liczba danych z programu C++! Oczekiwano {expected_values} liczb "
                f"(dla NUM_KERNELS={NUM_KERNELS}), a otrzymano {len(values)}: {values}"
            )

        row = [paths, round(bs_price, 6)]
        baseline_ms = values[0]  # Czas pierwszego kernela jako punkt odniesienia dla przyspieszenia

        console_parts = [f"Sciezki: {paths:>10,}"]

        for i in range(NUM_KERNELS):
            k_ms = values[2 * i]
            k_price = values[2 * i + 1]
            k_diff = abs(bs_price - k_price)
            k_speedup = (baseline_ms / k_ms) if k_ms > 0 else 0.0

            row.extend([
                round(k_ms, 4),
                round(k_price, 6),
                round(k_diff, 6),
                round(k_speedup, 2),
            ])

            label = get_kernel_label(i)
            console_parts.append(f"{label}: {k_ms:>7.3f} ms ({k_speedup:>5.2f}x, diff: {k_diff:.5f})")

        rows.append(row)
        print(" | ".join(console_parts))

    with open(OUTPUT_CSV, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(headers)
        writer.writerows(rows)

    print(f"\nZapisano wyniki do pliku: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()