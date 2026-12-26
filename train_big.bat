@echo off
chcp 65001 >nul
setlocal
set "HERE=%~dp0"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "OMP_NUM_THREADS=8"
set "OPENBLAS_NUM_THREADS=8"
rem Minio Big: 27.8M parameters, block 512, vocab 4096, PyTorch + CUDA.
rem Extra arguments (for example --resume) are appended after the defaults.
"%HERE%python\python.exe" "%HERE%train_gpu.py" ^
  --corpus "%HERE%data\chat_corpus.txt" ^
  --vocab-file "%HERE%data\chat_vocab_4096.json" ^
  --out-dir "%HERE%out_chat_big" ^
  --block 512 --d-model 512 --layers 8 --heads 8 --d-ff 1408 ^
  --dropout 0.1 --batch-size 8 --max-steps 20000 --time-budget 10800 ^
  --lr 8e-4 --min-lr 8e-5 --warmup 300 --weight-decay 0.1 ^
  --eval-every 500 --eval-batches 24 --log-every 50 ^
  --snapshot-every 1000 --snapshots %*
if errorlevel 1 pause
endlocal
