# DAIQUIRI reproduction implementation


## Installation (Linux, Python 3.10/3.11)

```
bash install.sh
source .venv/bin/activate
huggingface-cli login
```


## Smoke test
```
python run.py --dataset wt2 --method dynamic --out smoke --cal 2 --train 2 --test 2 --seq 128 --new 8 --hw-prompts 1 --repeats 1
```

### Full Run

for d in wt2 c4; do
    for m in 2 3 dynamic; do
        python run.py \
            --dataset "$d" \
            --method "$m" \
            --out "results/TITAN/1b/$d/$m"
    done
done
