@echo off
chcp 65001 >nul
setlocal
set "HERE=%~dp0"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "OMP_NUM_THREADS=8"
set "OPENBLAS_NUM_THREADS=8"
rem Minio Big 88M: d768, 12 layers, 12 heads, d_ff 2048, block 512, batch 4.
rem Corpus: data\chat_corpus_big.txt (synthetic + real Russian dialogues + classics).
rem Time budget 12h; extra arguments (for example --resume) are appended.
"%HERE%python\python.exe" "%HERE%train_gpu.py" ^
  --corpus "%HERE%data\chat_corpus_big.txt" ^
  --vocab-file "%HERE%data\chat_vocab_4096.json" ^
  --out-dir "%HERE%out_chat_100m" ^
  --block 512 --d-model 768 --layers 12 --heads 12 --d-ff 2048 ^
  --dropout 0.1 --batch-size 4 --max-steps 45000 --time-budget 43200 ^
  --lr 6e-4 --min-lr 6e-5 --warmup 500 --weight-decay 0.1 ^
  --eval-every 500 --eval-batches 24 --log-every 50 ^
  --snapshot-every 5000 --snapshots %*
if errorlevel 1 pause
endlocal
