# flower-fed: A Flower / PyTorch app

# 终端目录 
flower-fed

# 授权
mkdir -p ./dataset
chmod -R 777 ./dataset

mkdir -p ./logs
chmod -R 777 ./logs

mkdir -p ./shared
mkdir -p ./shared/client
mkdir -p ./shared/cluster
mkdir -p ./shared/server
chmod -R 777 ./shared

# 启动
pip install -e . 
flwr run . --run-config distill.warmup-rounds=0
nohup flwr run . & 
nohup bash run.sh > /dev/null 2>&1 &

ps -ef | grep run.sh
pkill -f run.sh

ps aux | grep flower-simulation

# 清理文件
sudo chmod -R 777 ./logs
rm -rf ./shared/clients.csv
rm -rf ./shared/splits.npz
find ./shared/client -mindepth 1 -delete
find ./shared/cluster -mindepth 1 -delete

G@7tF#9nW!pQ4sH*2uY6mD%8kX3vB&5jL^cZ1rT$eM0qP

^\s*\n
