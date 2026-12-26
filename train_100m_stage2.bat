@echo off
chcp 65001 >nul
setlocal
set "HERE=%~dp0"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "OMP_NUM_THREADS=8"
set "OPENBLAS_NUM_THREADS=8"
rem Minio Big 88M - stage 2: continue from out_chat_100m\minio.pt on the larger
rem corpus data\chat_corpus_big2.txt (real dialogues + classics + synthetic).
rem Warm restart: lr 3e-4 -> 3e-5 cosine up to step 300000, best-val keeps going.
rem Time budget 4 days (345600 s). Before the first launch save stage-1
rem minio.pt / minio_best.pt under other names (minio_stage1.pt, ...).
rem Resume continues from out_chat_100m\minio.pt and trainer_state.json (best_val).
"%HERE%python\python.exe" "%HERE%train_gpu.py" ^
  --corpus "%HERE%data\chat_corpus_big2.txt" ^
  --vocab-file "%HERE%data\chat_vocab_4096.json" ^
  --out-dir "%HERE%out_chat_100m" ^
  --block 512 --d-model 768 --layers 12 --heads 12 --d-ff 2048 ^
  --dropout 0.1 --batch-size 4 --max-steps 300000 --time-budget 345600 ^
  --lr 3e-4 --min-lr 3e-5 --warmup 1000 --weight-decay 0.1 ^
  --eval-every 1000 --eval-batches 24 --log-every 100 ^
  --snapshot-every 2000 --snapshots ^
  --resume %*
if errorlevel 1 pause
endlocal
