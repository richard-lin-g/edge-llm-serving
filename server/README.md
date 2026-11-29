# server

部署层。当前只有 **CPU 版镜像**，GPU 镜像与 compose 未做（原因见根 README §5 第 7 条）。

| 文件 | 状态 | 说明 |
|---|---|---|
| `Dockerfile.cpu` | 可用 | 只打包 FastAPI 层（`app/` + `data/`），模型与 llama-server 留在宿主，镜像 100 MB 级 |
| `Dockerfile.gpu` | **未做** | CUDA base + 权重挂载方案还没取数，不写空壳 |
| `docker-compose.yml` | **未做** | 同上 |

构建与运行：

```bash
docker build -f server/Dockerfile.cpu -t edge-llm-serving:cpu .
docker run --rm -p 18081:18081 -e LLAMA_URL=http://host.docker.internal:18080 edge-llm-serving:cpu
```

镜像里只有应用层，后端地址由 `LLAMA_URL` 指定；容器内端口 18081，与宿主脚本一致。

起 llama-server 的标准命令（CPU 机 `-ngl 0`，GPU 机 `-ngl 99`）：

```bash
llama-server -m "$MODEL" -ngl 99 -c 2048 -t 8 --host 127.0.0.1 --port 18080
curl -s http://127.0.0.1:18080/health
```
