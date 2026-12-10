@echo off
setlocal

:: Nazwa pliku wynikowego oraz lista wszystkich plików źródłowych .cu
set OUTPUT=gpu_benchmarks.exe
set SOURCES=gpu_benchmarks.cu GPU_variants/kernel_baseline.cu GPU_variants/kernel_shared_memory.cu GPU_variants/kernel_shared_philox.cu GPU_variants/kernel_shared_philox4.cu GPU_variants/kernel_grid_stride_loop.cu

echo Kompilowanie projektu CUDA (architektura sm_75)...
nvcc -O3 -lineinfo -arch=sm_75 -I. %SOURCES% -o %OUTPUT%

:: Sprawdzenie, czy kompilacja zakończyła się sukcesem
if %errorlevel% neq 0 (
    echo.
    echo [BLAD] Kompilacja nie powiodla sie!
    exit /b %errorlevel%
)

echo.
echo [SUKCES] Wygenerowano plik: %OUTPUT%
endlocal