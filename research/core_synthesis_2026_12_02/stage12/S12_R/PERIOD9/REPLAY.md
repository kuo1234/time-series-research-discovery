# PERIOD9｜重跑

在本目錄，`python3 -B read9.py --check` 用 NumPy 核對匿名曲線與逐筆答案，`python3 -B tables.py --check` 用標準庫核對鎖檔、真值承諾、起點、輸入去重及表格。兩者不寫檔。`predictions.csv` 的 0 表示拒答。

完整重建請在另一份 checkout 的本目錄操作。lab 需相鄰的 `S12_PERIOD` 與 `S7_SRC_RERUN` 環境，同 PERIOD8；`encode.load()` 檢查權重 SHA。以下以全新目錄為例：

```sh
ssh -q lab 'mkdir -m700 ~/explore_2612/S12_PERIOD9_replay'
scp -q ../../S12_X/P1B_P2A/{run.sh,encode.py,score.py,validate7.py} ../PERIOD8/run8.py generate.py job.sh lab:explore_2612/S12_PERIOD9_replay/
ssh -q lab 'cd ~/explore_2612/S12_PERIOD9_replay && { nohup setsid bash job.sh </dev/null >job.log 2>&1 & }'
until ssh -q -o ServerAliveInterval=15 -o ServerAliveCountMax=3 lab 'cd ~/explore_2612/S12_PERIOD9_replay && while ! test -f DONE && ! test -f FAILED; do sleep 5; done && tail -n 4 *.log'; do sleep 8; done
```

若 FAILED 或主機重啟，確認原工作已退出，再於同目錄重啟 job.sh；保留 private/key 與逐條 JSON，程式、輸入和起點指紋不符會停止。五程序按 i 除以5的餘數分工，合併時重算生成序列、驗指紋。原始曲線路徑 `lab:~/explore_2612/S12_PERIOD9/curves.csv`，SHA 見 index.json。新密鑰會改 key、排序和檔案 SHA，跨次比較應在開標後依 input_sha 配對。

另建無真值的目錄（與本目錄同層），放入 read9.py，在其中執行：

```sh
scp -q lab:explore_2612/S12_PERIOD9_replay/{index.json,starts.json,curves.csv} ./
gzip -n curves.csv
python3 -B read9.py
shasum -a 256 curves.csv.gz index.json starts.json predictions.csv read9.py >LOCK.sha256
```

先推送預測與鎖檔，再取 `lab:explore_2612/S12_PERIOD9_replay/private/truth.csv`。加入 tables.py、generate.py，執行 `python3 -B tables.py` 與兩個 `--check`。已公開的輸入重跑只驗重現性。
