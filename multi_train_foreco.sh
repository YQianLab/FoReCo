echo "开始训练，休眠5s";

sleep 3;

echo "开始训练计划1";
vit=l task=fsod shot=1 dataset=voc split=1 output=conprov5 bash scripts/train.sh ;
sleep 3;

echo "开始训练计划2";
vit=l task=fsod shot=1 dataset=voc split=2 output=conprov5 bash scripts/train.sh;
sleep 3;

echo "开始训练计划3";

vit=l task=fsod shot=1 dataset=voc split=3 output=conprov5 bash scripts/train.sh;
sleep 3;

echo "开始训练计划4";

vit=l task=fsod shot=2 dataset=voc split=1 output=conprov5 bash scripts/train.sh;
sleep 3;

echo "开始训练计划5";

vit=l task=fsod shot=2 dataset=voc split=2 output=conprov5 bash scripts/train.sh;

sleep 3;

echo "开始训练计划6";

vit=l task=fsod shot=2 dataset=voc split=3 output=conprov5 bash scripts/train.sh;
sleep 3;

echo "开始训练计划7";

vit=l task=fsod shot=3 dataset=voc split=1 output=conprov5 bash scripts/train.sh;
sleep 3;

echo "开始训练计划8";

vit=l task=fsod shot=3 dataset=voc split=2 output=conprov5 bash scripts/train.sh;
sleep 3;

echo "开始训练计划9";

vit=l task=fsod shot=3 dataset=voc split=3 output=conprov5 bash scripts/train.sh;
sleep 3;

echo "开始训练计划10";

vit=l task=fsod shot=5 dataset=voc split=1 output=conprov5 bash scripts/train.sh;
sleep 3;

echo "开始训练计划11";

vit=l task=fsod shot=5 dataset=voc split=2 output=conprov5 bash scripts/train.sh;
sleep 3;

echo "开始训练计划12";

vit=l task=fsod shot=5 dataset=voc split=3 output=conprov5 bash scripts/train.sh;
sleep 3;

echo "开始训练计划13";

vit=l task=fsod shot=10 dataset=voc split=3 output=conprov5 bash scripts/train.sh;
sleep 3;

