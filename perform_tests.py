import subprocess
import csv
import math

EXE_PATH = "./monte_carlo_timers.exe"
OUTPUT_CSV = "wyniki_testow_dlugosc_sciezek.csv"

def normal_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))

def calculate_black_scholes_price(S0: float, K: float, sigma: float, T: float, r: float = 0.0) -> float:
    d1 = (math.log(S0 / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    return S0 * normal_cdf(d1) - K * normal_cdf(d2)

# Stałe parametry modelu (zgodne z wartościami w monte_carlo.cu)
S0 = 0.8
strike = 1.5
sigma = 0.2
dt = 1.0
r = 0.0
path_length = 1000

# Jednorazowe wyliczenie ceny analitycznej Blacka-Scholesa przed testami
T = path_length * dt
bs_price = calculate_black_scholes_price(S0, strike, sigma, T, r)
print(f"Cena analityczna Blacka-Scholesa: {bs_price:.6f}\n")

# Konfiguracja serii testowej
test_paths = [500_000, 1_000_000]
warmup_runs = 2
measure_runs = 5

results = []

print(f"{'Sciezki':>12} | {'CPU [ms]':>9} | {'GPU [ms]':>9} | {'Speedup':>8} | {'Blad CPU':>10} | {'Blad GPU':>10}")
print("-" * 74)

for paths in test_paths:
    proc = subprocess.run(
        [EXE_PATH, str(paths), str(path_length), str(warmup_runs), str(measure_runs)],
        capture_output=True,
        text=True,
        check=True
    )

    n_paths, cpu_ms, gpu_ms, cpu_price, gpu_price = proc.stdout.strip().split(";")

    n_paths = int(n_paths)
    cpu_ms = float(cpu_ms)
    gpu_ms = float(gpu_ms)
    cpu_price = float(cpu_price)
    gpu_price = float(gpu_price)

    speedup = cpu_ms / gpu_ms if gpu_ms > 0 else 0.0
    cpu_diff = abs(bs_price - cpu_price)
    gpu_diff = abs(bs_price - gpu_price)

    results.append([
        n_paths,
        round(cpu_ms, 4),
        round(gpu_ms, 4),
        round(speedup, 2),
        cpu_price,
        gpu_price,
        cpu_diff,
        gpu_diff
    ])

    print(f"{n_paths:>12,} | {cpu_ms:>9.3f} | {gpu_ms:>9.3f} | {speedup:>7.2f}x | {cpu_diff:>10.6f} | {gpu_diff:>10.6f}")

# Zapis wyników wraz z błędami aproksymacji do pliku CSV
with open(OUTPUT_CSV, mode="w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f, delimiter=";")
    writer.writerow([
        "numberOfPaths", "CPU_ms", "GPU_ms", "Speedup",
        "CPU_price", "GPU_price", "CPU_BS_diff", "GPU_BS_diff"
    ])
    writer.writerows(results)

print(f"\nZapisano wyniki do pliku: {OUTPUT_CSV}")