# Sol 全量评测守护

> 仅用于历史四组实验。七组正式评测请看 [FINAL7.md](FINAL7.md)。

所有命令在 RoboTwin 目录运行。sol_exp 是原评测，sol_watchdog 独立监控。自动恢复的批次由守护程序启动，输出追加到 sol_full.log，可能不再显示在 sol_exp 窗口。

```bash
D=cv_homework/outputs/param_sol_test80
tail -n 5 "$D/watchdog.log"
tail -n 6 "$D/progress.log"
tmux ls
```

仅停守护，保留当前批次运行。下次轮询生效。

```bash
touch cv_homework/outputs/param_sol_test80/watchdog.stop
```

同时请求评测在本次提交后停下。

```bash
touch cv_homework/outputs/param_sol_test80/{watchdog.stop,stop}
```

重新开启时先确认原守护已退出。若此前已停评测，先在 sol_exp 内手动执行 ./cv_homework/run_sol.sh run --interval 30，等新会话记录产生并由评测器清除 stop，再另开终端执行以下命令。保留已用重启次数。

```bash
D=cv_homework/outputs/param_sol_test80
if test -f "$D/watchdog.stop"; then mv "$D/watchdog.stop" "$D/watchdog.stop.$(date +%s)"; fi
tmux new-session -d -s sol_watchdog -c "$PWD" '/usr/bin/python3 -B cv_homework/sol_watchdog.py'
```

每轮检查后等 60 秒。原批次持锁时不启动第二份，进度超过 420 秒未写入只记告警。评测器本身管理生成和仿真超时。锁释放后检测异常退出，累计最多四次重启，依次等待至少 3、10、20、30 分钟。启动前再次核对冻结协议、剩余工作、锁、手动停止和会话。复用原预算及请求缓存，失败请求按已消耗处理。资源检查要求 /tmp 至少 5 GiB、项目盘至少 20 GiB、GPU 0 对应 PCI 61:00.0 且空闲至少 4096 MiB。条件不足等待，不切换卡。

完成、停止标记、interrupted=true、最近请求明确的鉴权或部分配置错误、协议校验失败、重启额度用完时退出。原程序对 SIGINT 和 SIGTERM 记录相同，不能区分操作者和系统来源。若中断被记为主动停止，需要手动恢复。机器重启、tmux 服务被清理、共享文件系统故障不在保障范围内。日志和计数在 watchdog.log 和 watchdog.json。
